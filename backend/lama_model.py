import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import os


class FourierUnit(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv_layer = nn.Conv2d(in_channels * 2, in_channels * 2, 1, bias=False)
        self.bn = nn.BatchNorm2d(in_channels * 2)

    def forward(self, x):
        batch = x.shape[0]
        fft_dim = (-2, -1)
        ffted = torch.fft.rfftn(x, dim=fft_dim, norm="ortho")
        ffted = torch.stack((ffted.real, ffted.imag), dim=-1)
        ffted = ffted.permute(0, 1, 4, 2, 3).contiguous()
        ffted = ffted.view(batch, -1, ffted.shape[3], ffted.shape[4])
        ffted = self.conv_layer(ffted)
        ffted = self.bn(ffted)
        ffted = F.relu(ffted, inplace=True)
        ffted = ffted.view(batch, -1, 2, ffted.shape[2], ffted.shape[3])
        ffted = ffted.permute(0, 1, 3, 4, 2).contiguous()
        ffted = torch.complex(ffted[..., 0], ffted[..., 1])
        output = torch.fft.irfftn(ffted, s=x.shape[-2:], dim=fft_dim, norm="ortho")
        return output


class SpectralTransform(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 2, 1, bias=False),
            nn.BatchNorm2d(out_channels // 2),
            nn.ReLU(inplace=True),
        )
        self.fu = FourierUnit(out_channels // 2)
        self.conv2 = nn.Conv2d(out_channels // 2, out_channels, 1, bias=False)

    def forward(self, x):
        x = self.conv1(x)
        x = self.fu(x) + x
        x = self.conv2(x)
        return x


class FFC(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, ratio_gin, ratio_gout, stride=1, padding=0):
        super().__init__()
        in_lg = int(in_ch * ratio_gin)
        in_ll = in_ch - in_lg
        out_lg = int(out_ch * ratio_gout)
        out_ll = out_ch - out_lg

        self.convl2l = nn.Conv2d(in_ll, out_ll, kernel, stride, padding, bias=False) if out_ll > 0 and in_ll > 0 else None
        self.convl2g = nn.Conv2d(in_ll, out_lg, kernel, stride, padding, bias=False) if out_lg > 0 and in_ll > 0 else None
        self.convg2l = nn.Conv2d(in_lg, out_ll, kernel, stride, padding, bias=False) if out_ll > 0 and in_lg > 0 else None
        self.convg2g = SpectralTransform(in_lg, out_lg) if out_lg > 0 and in_lg > 0 else None

        self.gate = nn.Identity()

    def forward(self, x):
        x_l, x_g = x if isinstance(x, tuple) else (x, 0)
        out_l, out_g = 0, 0

        if self.convl2l is not None:
            out_l = self.convl2l(x_l)
        if self.convg2l is not None:
            out_l = out_l + self.convg2l(x_g)

        if self.convl2g is not None:
            out_g = self.convl2g(x_l)
        if self.convg2g is not None:
            out_g = out_g + self.convg2g(x_g)

        return out_l, out_g


class FFC_BN_ACT(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, ratio_gin, ratio_gout, stride=1, padding=0, activation=True):
        super().__init__()
        out_ll = out_ch - int(out_ch * ratio_gout)
        out_lg = int(out_ch * ratio_gout)

        self.ffc = FFC(in_ch, out_ch, kernel, ratio_gin, ratio_gout, stride, padding)
        self.bn_l = nn.BatchNorm2d(out_ll) if out_ll > 0 else nn.Identity()
        self.bn_g = nn.BatchNorm2d(out_lg) if out_lg > 0 else nn.Identity()
        self.activation = activation

    def forward(self, x):
        x_l, x_g = self.ffc(x)
        x_l = self.bn_l(x_l) if isinstance(x_l, torch.Tensor) else x_l
        x_g = self.bn_g(x_g) if isinstance(x_g, torch.Tensor) else x_g
        if self.activation:
            x_l = F.relu(x_l, inplace=True) if isinstance(x_l, torch.Tensor) else x_l
            x_g = F.relu(x_g, inplace=True) if isinstance(x_g, torch.Tensor) else x_g
        return x_l, x_g


class FFCResnetBlock(nn.Module):
    def __init__(self, channels, ratio_g=0.75):
        super().__init__()
        ch_l = channels - int(channels * ratio_g)
        ch_g = int(channels * ratio_g)
        self.conv1 = FFC_BN_ACT(channels, channels, 3, ratio_g, ratio_g, padding=1)
        self.conv2 = FFC_BN_ACT(channels, channels, 3, ratio_g, ratio_g, padding=1, activation=False)

    def forward(self, x):
        x_l, x_g = x
        rl, rg = x_l, x_g
        x_l, x_g = self.conv1((x_l, x_g))
        x_l, x_g = self.conv2((x_l, x_g))
        x_l = x_l + rl
        x_g = x_g + rg
        x_l = F.relu(x_l, inplace=True)
        x_g = F.relu(x_g, inplace=True)
        return x_l, x_g


class ConcatTupleLayer(nn.Module):
    def forward(self, x):
        return torch.cat(x, dim=1)


class LamaGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.ReflectionPad2d(3),                                          # 0
            FFC_BN_ACT(4, 64, 7, ratio_gin=0, ratio_gout=0),               # 1
            FFC_BN_ACT(64, 128, 3, ratio_gin=0, ratio_gout=0, stride=2, padding=1),  # 2
            FFC_BN_ACT(128, 256, 3, ratio_gin=0, ratio_gout=0, stride=2, padding=1), # 3
            FFC_BN_ACT(256, 512, 3, ratio_gin=0, ratio_gout=0.75, stride=2, padding=1), # 4
            *[FFCResnetBlock(512, ratio_g=0.75) for _ in range(18)],        # 5-22
            ConcatTupleLayer(),                                             # 23
            nn.ConvTranspose2d(512, 256, 3, stride=2, padding=1, output_padding=1), # 24
            nn.BatchNorm2d(256),                                            # 25
            nn.ReLU(True),                                                  # 26
            nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1), # 27
            nn.BatchNorm2d(128),                                            # 28
            nn.ReLU(True),                                                  # 29
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),  # 30
            nn.BatchNorm2d(64),                                             # 31
            nn.ReLU(True),                                                  # 32
            nn.ReflectionPad2d(3),                                          # 33
            nn.Conv2d(64, 3, 7),                                            # 34
        )

    def forward(self, x):
        return self.model(x)


class LamaInpainter:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None

    def load(self, model_path: str):
        self.model = LamaGenerator()
        if model_path.endswith(".safetensors"):
            from safetensors.torch import load_file
            state = load_file(model_path)
        else:
            state = torch.load(model_path, map_location="cpu")

        gen_state = {k.replace("generator.", "", 1): v for k, v in state.items() if k.startswith("generator.")}
        self.model.load_state_dict(gen_state, strict=False)
        self.model.to(self.device).eval()

    @torch.no_grad()
    def __call__(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        # pad to multiple of 8
        ph = (8 - h % 8) % 8
        pw = (8 - w % 8) % 8
        img_pad = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        mask_pad = np.pad(mask, ((0, ph), (0, pw)), mode="reflect")

        img_t = torch.from_numpy(img_pad).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        mask_t = torch.from_numpy(mask_pad).float().unsqueeze(0).unsqueeze(0) / 255.0
        mask_t = (mask_t > 0.5).float()

        inp = torch.cat([img_t * (1 - mask_t), mask_t], dim=1).to(self.device)
        out = self.model(inp)
        out = torch.sigmoid(out)
        out = out * mask_t.to(self.device) + img_t.to(self.device) * (1 - mask_t.to(self.device))

        result = (out[0].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        return result[:h, :w]


_inpainter = None


def _find_lama_model_path():
    cache_dir = os.path.join(
        os.path.expanduser("~"),
        ".cache",
        "huggingface",
        "hub",
        "models--anyisalin--Big-Lama",
    )
    for root, dirs, files in os.walk(cache_dir):
        for f in files:
            if f == "big-lama.safetensors":
                return os.path.join(root, f)
    return None


def has_lama_model():
    model_path = _find_lama_model_path()
    if model_path is None:
        return False, "未在 Hugging Face 缓存中找到 big-lama.safetensors。"
    return True, ""


def get_lama_inpainter() -> LamaInpainter:
    global _inpainter
    if _inpainter is None:
        _inpainter = LamaInpainter()
        model_path = _find_lama_model_path()
        if model_path is None:
            raise FileNotFoundError("big-lama.safetensors not found. Run download first.")
        _inpainter.load(model_path)
    return _inpainter

# AI Watermark Remover

A local web app for removing small bottom-right image watermarks. The backend uses FastAPI and Big-LaMa inpainting through a TorchScript model. The frontend uploads an image, runs automatic watermark detection, and returns a repaired result.

## Requirements

- Windows
- Python 3.13 or newer
- Internet access on first run, used to install dependencies and download the Big-LaMa model

## Start

Double-click:

```bat
启动去水印网页.bat
```

Then open:

```text
http://127.0.0.1:8000/
```

For phone access on the same Wi-Fi, open the computer LAN address, for example:

```text
http://192.168.x.x:8000/
```

## Notes

- The first run can take several minutes because PyTorch and the Big-LaMa model are downloaded.
- The model cache is stored by PyTorch under the user cache directory.
- Keep the computer running while using the page from a phone or another device.

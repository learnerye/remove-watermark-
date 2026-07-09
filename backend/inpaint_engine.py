import cv2
import numpy as np

_simple_lama = None


def _decode_image(image_bytes: bytes):
    img = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("无法读取图片，请换一张图片再试。")
    return img


def _decode_inputs(image_bytes: bytes, mask_bytes: bytes):
    img = _decode_image(image_bytes)
    mask = cv2.imdecode(np.frombuffer(mask_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise ValueError("无法读取涂抹区域，请重新上传。")

    if mask.shape[:2] != img.shape[:2]:
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    if cv2.countNonZero(mask) == 0:
        raise ValueError("还没有涂抹需要去除的水印区域。")

    return img, mask


def _build_masks(mask: np.ndarray, mask_expand: int, mask_feather: int):
    hard_mask = mask.copy()

    if mask_expand > 0:
        kernel_size = mask_expand * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        hard_mask = cv2.dilate(hard_mask, kernel, iterations=1)

    blend_mask = hard_mask.astype(np.float32) / 255.0
    if mask_feather > 0:
        blur_size = mask_feather * 2 + 1
        blend_mask = cv2.GaussianBlur(blend_mask, (blur_size, blur_size), 0)

    blend_mask = np.clip(blend_mask, 0.0, 1.0)
    return hard_mask, blend_mask[..., None]


def _blend_result(original: np.ndarray, restored: np.ndarray, blend_mask: np.ndarray) -> np.ndarray:
    original_f = original.astype(np.float32)
    restored_f = restored.astype(np.float32)
    blended = restored_f * blend_mask + original_f * (1.0 - blend_mask)
    return np.clip(blended, 0, 255).astype(np.uint8)


def _encode_png(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("结果图片生成失败。")
    return encoded.tobytes()


def _component_mask(binary: np.ndarray, min_area: int, max_area: int):
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, 8)
    filtered = np.zeros_like(binary)
    height, width = binary.shape[:2]

    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        cx, cy = centroids[label]
        if area < min_area or area > max_area:
            continue
        if w < 2 or h < 2:
            continue
        if w > width * 0.75 or h > height * 0.55:
            continue
        if cx < width * 0.25 or cy < height * 0.25:
            continue
        filtered[labels == label] = 255

    return filtered


def detect_corner_watermark_mask(image: np.ndarray) -> np.ndarray:
    img_h, img_w = image.shape[:2]
    x0 = max(0, img_w - max(180, int(img_w * 0.30)))
    y0 = max(0, img_h - max(44, int(img_h * 0.14)))
    crop = image[y0:img_h, x0:img_w]
    crop_h, crop_w = crop.shape[:2]

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    small_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
    top_hat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, small_kernel)

    light_text = ((value > 145) & (saturation < 85)).astype(np.uint8) * 255
    bright_detail = ((top_hat > 16) & (gray > 120) & (saturation < 125)).astype(np.uint8) * 255
    binary = cv2.bitwise_or(light_text, bright_detail)

    binary = cv2.medianBlur(binary, 3)
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)),
    )

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, 8)
    filtered = np.zeros((crop_h, crop_w), dtype=np.uint8)
    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        if area < 3:
            continue
        if area > max(260, int(img_w * img_h * 0.00045)):
            continue
        if w > crop_w * 0.42 or h > crop_h * 0.55:
            continue
        cx, cy = centroids[label]
        if cx < crop_w * 0.18 or cy < crop_h * 0.18:
            continue
        filtered[labels == label] = 255

    if cv2.countNonZero(filtered) == 0:
        fallback_w = max(120, int(img_w * 0.22))
        fallback_h = max(34, int(img_h * 0.09))
        fx0 = max(0, crop_w - fallback_w)
        fy0 = max(0, crop_h - fallback_h)
        filtered[fy0:crop_h, fx0:crop_w] = cv2.bitwise_or(
            light_text[fy0:crop_h, fx0:crop_w],
            bright_detail[fy0:crop_h, fx0:crop_w],
        )

    crop_mask = cv2.dilate(filtered, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    mask[y0:img_h, x0:img_w] = crop_mask

    max_mask_area = max(400, int(img_w * img_h * 0.012))
    if cv2.countNonZero(mask) > max_mask_area:
        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        fallback_w = max(120, int(img_w * 0.22))
        fallback_h = max(34, int(img_h * 0.09))
        rx0 = max(0, img_w - fallback_w)
        ry0 = max(0, img_h - fallback_h)
        local = image[ry0:img_h, rx0:img_w]
        local_hsv = cv2.cvtColor(local, cv2.COLOR_BGR2HSV)
        local_gray = cv2.cvtColor(local, cv2.COLOR_BGR2GRAY)
        local_tophat = cv2.morphologyEx(
            local_gray,
            cv2.MORPH_TOPHAT,
            cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17)),
        )
        local_mask = (
            ((local_hsv[:, :, 2] > 145) & (local_hsv[:, :, 1] < 85))
            | ((local_tophat > 16) & (local_gray > 120))
        ).astype(np.uint8) * 255
        local_mask = cv2.dilate(local_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
        mask[ry0:img_h, rx0:img_w] = local_mask

    return mask


def _corner_scan_regions(img_w: int, img_h: int):
    scan_w = min(img_w, max(220, int(img_w * 0.34)))
    scan_h = min(img_h, max(72, int(img_h * 0.18)))
    return [
        (0, 0, scan_w, scan_h),
        (img_w - scan_w, 0, img_w, scan_h),
        (0, img_h - scan_h, scan_w, img_h),
        (img_w - scan_w, img_h - scan_h, img_w, img_h),
    ]


def _light_watermark_pixels(crop: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    top_hat = cv2.morphologyEx(
        gray,
        cv2.MORPH_TOPHAT,
        cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17)),
    )
    local_mean = cv2.GaussianBlur(gray, (0, 0), 3)
    local_contrast = cv2.absdiff(gray, local_mean)

    edge_text = ((value > 105) & (saturation < 170) & ((top_hat > 4) | (local_contrast > 5))).astype(np.uint8) * 255
    pale_text = ((value > 165) & (saturation < 125) & ((top_hat > 1) & (local_contrast > 1))).astype(np.uint8) * 255
    binary = cv2.bitwise_or(edge_text, pale_text)

    binary = cv2.medianBlur(binary, 3)
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)),
    )
    return binary


def _filter_watermark_components(binary: np.ndarray, image_area: int) -> np.ndarray:
    crop_h, crop_w = binary.shape[:2]
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    filtered = np.zeros((crop_h, crop_w), dtype=np.uint8)
    max_area = max(320, int(image_area * 0.00055))

    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        if area < 3 or area > max_area:
            continue
        if w < 2 or h < 2:
            continue
        if w > crop_w * 0.55 or h > crop_h * 0.65:
            continue
        filtered[labels == label] = 255

    return filtered


def _best_corner_candidate(crop_mask: np.ndarray, image_area: int) -> np.ndarray:
    crop_h, crop_w = crop_mask.shape[:2]
    joined = cv2.dilate(
        crop_mask,
        cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5)),
        iterations=2,
    )
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(joined, 8)
    candidate = np.zeros_like(crop_mask)

    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        if area < 8:
            continue
        if area > max(5000, int(image_area * 0.018)):
            continue
        if w > crop_w * 0.82 or h > crop_h * 0.75:
            continue
        if w < 8 or h < 5:
            continue

        pad_x = max(16, w // 2)
        pad_y = max(8, h)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(crop_w, x + w + pad_x)
        y2 = min(crop_h, y + h + pad_y)
        local_pixels = crop_mask[y1:y2, x1:x2]
        if cv2.countNonZero(local_pixels) < 6:
            continue
        candidate[y1:y2, x1:x2] = 255

    return candidate


def detect_corner_watermark_mask(image: np.ndarray) -> np.ndarray:
    img_h, img_w = image.shape[:2]
    image_area = img_w * img_h
    mask = np.zeros((img_h, img_w), dtype=np.uint8)

    for x1, y1, x2, y2 in _corner_scan_regions(img_w, img_h):
        crop = image[y1:y2, x1:x2]
        binary = _light_watermark_pixels(crop)
        filtered = _filter_watermark_components(binary, image_area)
        candidate = _best_corner_candidate(filtered, image_area)
        if cv2.countNonZero(candidate) == 0:
            continue

        candidate = cv2.dilate(
            candidate,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            iterations=1,
        )
        mask[y1:y2, x1:x2] = cv2.bitwise_or(mask[y1:y2, x1:x2], candidate)

    max_mask_area = max(600, int(image_area * 0.018))
    if cv2.countNonZero(mask) > max_mask_area:
        cleaned = np.zeros_like(mask)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        for label in range(1, num_labels):
            area = stats[label, cv2.CC_STAT_AREA]
            if 4 <= area <= max(420, int(image_area * 0.0012)):
                cleaned[labels == label] = 255
        mask = cleaned

    if cv2.countNonZero(mask) == 0:
        mask = _fallback_badge_mask(image)

    return mask


def _fallback_badge_mask(image: np.ndarray) -> np.ndarray:
    img_h, img_w = image.shape[:2]
    badge_w = min(max(86, int(img_w * 0.13)), int(img_w * 0.28))
    badge_h = min(max(34, int(img_h * 0.055)), int(img_h * 0.16))
    margin_x = max(10, int(img_w * 0.018))
    margin_y = max(10, int(img_h * 0.018))

    candidates = [
        (margin_x, margin_y, badge_w, badge_h),
        (img_w - margin_x - badge_w, margin_y, badge_w, badge_h),
        (margin_x, img_h - margin_y - badge_h, badge_w, badge_h),
        (img_w - margin_x - badge_w, img_h - margin_y - badge_h, badge_w, badge_h),
    ]

    best_rect = None
    best_score = -1.0
    for x, y, w, h in candidates:
        crop = image[y:y + h, x:x + w]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        edges = cv2.Canny(gray, 12, 42)
        top_hat = cv2.morphologyEx(
            gray,
            cv2.MORPH_TOPHAT,
            cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)),
        )

        pale_ratio = float(np.mean((hsv[:, :, 2] > 125) & (hsv[:, :, 1] < 135)))
        edge_ratio = float(np.mean(edges > 0))
        detail_ratio = float(np.mean(top_hat > 4))
        texture_penalty = float(np.std(gray)) / 255.0
        score = pale_ratio * 0.9 + edge_ratio * 2.4 + detail_ratio * 1.7 - texture_penalty * 0.25

        if score > best_score:
            best_score = score
            best_rect = (x, y, w, h)

    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    if best_rect is None:
        return mask

    x, y, w, h = best_rect
    pad_x = max(6, w // 12)
    pad_y = max(4, h // 8)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(img_w, x + w + pad_x)
    y2 = min(img_h, y + h + pad_y)
    cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
    return mask


def _all_corner_badge_mask(image: np.ndarray) -> np.ndarray:
    img_h, img_w = image.shape[:2]
    badge_w = min(max(96, int(img_w * 0.14)), int(img_w * 0.30))
    badge_h = min(max(38, int(img_h * 0.065)), int(img_h * 0.18))
    margin_x = max(8, int(img_w * 0.014))
    margin_y = max(8, int(img_h * 0.014))
    mask = np.zeros((img_h, img_w), dtype=np.uint8)

    for x, y in [
        (margin_x, margin_y),
        (img_w - margin_x - badge_w, margin_y),
        (margin_x, img_h - margin_y - badge_h),
        (img_w - margin_x - badge_w, img_h - margin_y - badge_h),
    ]:
        cv2.rectangle(mask, (x, y), (x + badge_w, y + badge_h), 255, -1)

    return mask


def _corner_badge_rectangles(img_w: int, img_h: int):
    badge_w = min(max(136, int(img_w * 0.18)), int(img_w * 0.36))
    badge_h = min(max(64, int(img_h * 0.10)), int(img_h * 0.24))
    margin_x = max(4, int(img_w * 0.008))
    margin_y = max(4, int(img_h * 0.008))
    return [
        (margin_x, margin_y, badge_w, badge_h),
        (img_w - margin_x - badge_w, margin_y, badge_w, badge_h),
        (margin_x, img_h - margin_y - badge_h, badge_w, badge_h),
        (img_w - margin_x - badge_w, img_h - margin_y - badge_h, badge_w, badge_h),
    ]


def _expand_to_corner_badges(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    img_h, img_w = image.shape[:2]
    if cv2.countNonZero(mask) == 0:
        return _all_corner_badge_mask(image)

    expanded = np.zeros_like(mask)
    corner_rects = _corner_badge_rectangles(img_w, img_h)
    corner_hits = [False, False, False, False]
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)

    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if area < 8:
            continue
        cx, cy = centroids[label]
        if cx < img_w * 0.5 and cy < img_h * 0.5:
            corner_hits[0] = True
        elif cx >= img_w * 0.5 and cy < img_h * 0.5:
            corner_hits[1] = True
        elif cx < img_w * 0.5 and cy >= img_h * 0.5:
            corner_hits[2] = True
        else:
            corner_hits[3] = True

    if not any(corner_hits):
        return _all_corner_badge_mask(image)

    for hit, (x, y, w, h) in zip(corner_hits, corner_rects):
        if hit:
            cv2.rectangle(expanded, (x, y), (x + w, y + h), 255, -1)

    return expanded


def _get_simple_lama():
    global _simple_lama
    if _simple_lama is None:
        from simple_lama_inpainting import SimpleLama

        _simple_lama = SimpleLama()
    return _simple_lama


def _inpaint_lama_roi(image: np.ndarray, mask: np.ndarray, mask_expand: int = 4, mask_feather: int = 6) -> np.ndarray:
    from PIL import Image

    hard_mask, blend_mask = _build_masks(mask, mask_expand=mask_expand, mask_feather=mask_feather)
    x, y, w, h = _mask_bbox(hard_mask)
    img_h, img_w = image.shape[:2]
    margin = max(80, min(260, max(w, h) * 4))
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(img_w, x + w + margin)
    y2 = min(img_h, y + h + margin)

    roi = image[y1:y2, x1:x2]
    roi_mask = hard_mask[y1:y2, x1:x2]

    pad = max(32, min(96, max(w, h) * 2))
    roi_pad = cv2.copyMakeBorder(roi, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    mask_pad = cv2.copyMakeBorder(roi_mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)

    result_pil = _get_simple_lama()(
        Image.fromarray(cv2.cvtColor(roi_pad, cv2.COLOR_BGR2RGB)),
        Image.fromarray(mask_pad).convert("L"),
    )
    result_bgr = cv2.cvtColor(np.array(result_pil), cv2.COLOR_RGB2BGR)
    result_bgr = result_bgr[pad:pad + roi.shape[0], pad:pad + roi.shape[1]]

    output = image.copy()
    local_alpha = blend_mask[y1:y2, x1:x2]
    output[y1:y2, x1:x2] = _blend_result(roi, result_bgr, local_alpha)
    return output


def _is_smooth_component(image: np.ndarray, mask: np.ndarray) -> bool:
    x, y, w, h = _mask_bbox(mask)
    img_h, img_w = image.shape[:2]
    margin = max(12, min(48, max(w, h)))
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(img_w, x + w + margin)
    y2 = min(img_h, y + h + margin)
    gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    lap_std = float(cv2.Laplacian(gray, cv2.CV_32F).std())
    return lap_std < 7.0


def _inpaint_smooth_gradient(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    hard_mask, blend_mask = _build_masks(mask, mask_expand=5, mask_feather=16)
    x, y, w, h = _mask_bbox(hard_mask)
    img_h, img_w = image.shape[:2]
    margin = max(18, min(72, max(w, h) * 2))
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(img_w, x + w + margin)
    y2 = min(img_h, y + h + margin)

    roi = image[y1:y2, x1:x2].astype(np.float32)
    roi_mask = hard_mask[y1:y2, x1:x2] > 0
    yy, xx = np.mgrid[0:roi.shape[0], 0:roi.shape[1]]
    sample = ~roi_mask

    if int(sample.sum()) < 20:
        return _inpaint_lama_roi(image, mask)

    coords = np.column_stack([xx[sample], yy[sample], np.ones(int(sample.sum()))])
    fill = roi.copy()
    target_coords = np.column_stack([xx[roi_mask], yy[roi_mask], np.ones(int(roi_mask.sum()))])

    for channel in range(3):
        values = roi[:, :, channel][sample]
        coeff, *_ = np.linalg.lstsq(coords, values, rcond=None)
        fill[:, :, channel][roi_mask] = target_coords @ coeff

    fill = np.clip(fill, 0, 255).astype(np.uint8)
    output = image.copy()
    output[y1:y2, x1:x2] = _blend_result(image[y1:y2, x1:x2], fill, blend_mask[y1:y2, x1:x2])
    return output


def _inpaint_lama_components(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    output = image.copy()

    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if area < 20:
            continue
        component_mask = np.zeros(mask.shape, dtype=np.uint8)
        component_mask[labels == label] = 255
        if _is_smooth_component(output, component_mask):
            output = _inpaint_smooth_gradient(output, component_mask)
        else:
            output = _inpaint_lama_roi(output, component_mask)

    return output


def auto_remove_watermark(image_bytes: bytes) -> bytes:
    img = _decode_image(image_bytes)
    mask = detect_corner_watermark_mask(img)
    mask = _expand_to_corner_badges(img, mask)

    result = _inpaint_lama_components(img, mask)
    return _encode_png(result)


def get_available_engines():
    engines = [
        {
            "id": "corner_patch",
            "name": "边角水印",
            "available": True,
            "description": "适合右下角、左下角等贴边小水印，优先保留草地、天空等纹理。",
        },
        {
            "id": "opencv",
            "name": "普通模式",
            "available": True,
            "description": "启动快，适合小面积文字、水印和污点。",
        }
    ]

    try:
        from lama_model import has_lama_model

        lama_available, reason = has_lama_model()
    except Exception as exc:
        lama_available, reason = False, str(exc)

    engines.append(
        {
            "id": "lama",
            "name": "高质量模式",
            "available": lama_available,
            "description": "适合复杂背景，首次加载较慢。",
            "reason": reason,
        }
    )
    return engines


def _mask_bbox(mask: np.ndarray):
    points = cv2.findNonZero(mask)
    if points is None:
        raise ValueError("还没有涂抹需要去除的水印区域。")
    x, y, w, h = cv2.boundingRect(points)
    return x, y, w, h


def _clip_rect(x: int, y: int, w: int, h: int, img_w: int, img_h: int):
    x = max(0, min(x, img_w - 1))
    y = max(0, min(y, img_h - 1))
    w = max(1, min(w, img_w - x))
    h = max(1, min(h, img_h - y))
    return x, y, w, h


def _source_candidates(x: int, y: int, w: int, h: int, img_w: int, img_h: int):
    gap = max(4, min(w, h) // 6)
    offsets = [
        (-w - gap, 0),
        (0, -h - gap),
        (-w - gap, -h - gap),
        (-max(12, w // 2), 0),
        (0, -max(12, h // 2)),
        (-w * 2 - gap, 0),
        (0, -h * 2 - gap),
        (w + gap, 0),
        (0, h + gap),
        (w + gap, -h - gap),
        (-w - gap, h + gap),
    ]

    seen = set()
    for dx, dy in offsets:
        sx, sy, sw, sh = _clip_rect(x + dx, y + dy, w, h, img_w, img_h)
        if sw == w and sh == h and (sx, sy) not in seen:
            seen.add((sx, sy))
            yield sx, sy


def _rect_boundary_sample(image: np.ndarray, x: int, y: int, w: int, h: int):
    band = max(2, min(w, h) // 8)
    roi = image[y:y + h, x:x + w]
    samples = [
        roi[:band, :, :],
        roi[-band:, :, :],
        roi[:, :band, :],
        roi[:, -band:, :],
    ]
    return np.concatenate([sample.reshape(-1, 3) for sample in samples], axis=0)


def _score_source_patch(image: np.ndarray, mask: np.ndarray, target_rect, source_xy):
    x, y, w, h = target_rect
    sx, sy = source_xy
    source_mask = mask[sy:sy + h, sx:sx + w]
    masked_ratio = cv2.countNonZero(source_mask) / float(w * h)
    if masked_ratio > 0.02:
        return float("inf")

    target_boundary = _rect_boundary_sample(image, x, y, w, h).astype(np.float32)
    source_boundary = _rect_boundary_sample(image, sx, sy, w, h).astype(np.float32)
    color_score = float(np.mean(np.abs(target_boundary.mean(axis=0) - source_boundary.mean(axis=0))))
    distance_score = ((sx - x) ** 2 + (sy - y) ** 2) ** 0.5 * 0.02
    return color_score + distance_score


def _best_source_patch(image: np.ndarray, mask: np.ndarray, target_rect):
    x, y, w, h = target_rect
    img_h, img_w = image.shape[:2]
    candidates = list(_source_candidates(x, y, w, h, img_w, img_h))
    if not candidates:
        return None

    best = min(candidates, key=lambda pos: _score_source_patch(image, mask, target_rect, pos))
    if _score_source_patch(image, mask, target_rect, best) == float("inf"):
        return None
    return best


def _patch_fill(image: np.ndarray, mask: np.ndarray, blend_mask: np.ndarray) -> np.ndarray | None:
    img_h, img_w = image.shape[:2]
    x, y, w, h = _mask_bbox(mask)

    pad = max(10, min(img_w, img_h) // 120)
    x, y, w, h = _clip_rect(x - pad, y - pad, w + pad * 2, h + pad * 2, img_w, img_h)
    target_rect = (x, y, w, h)
    source_xy = _best_source_patch(image, mask, target_rect)
    if source_xy is None:
        return None

    sx, sy = source_xy
    source_patch = image[sy:sy + h, sx:sx + w].copy()
    patch_result = image.copy()
    patch_result[y:y + h, x:x + w] = source_patch

    local_alpha = blend_mask[y:y + h, x:x + w]
    local_alpha = cv2.GaussianBlur(local_alpha, (0, 0), sigmaX=max(2, min(w, h) / 10))
    local_alpha = np.clip(local_alpha, 0.0, 1.0)

    output = image.astype(np.float32)
    output[y:y + h, x:x + w] = (
        patch_result[y:y + h, x:x + w].astype(np.float32) * local_alpha
        + image[y:y + h, x:x + w].astype(np.float32) * (1.0 - local_alpha)
    )
    return np.clip(output, 0, 255).astype(np.uint8)


def inpaint_corner_patch(
    image_bytes: bytes,
    mask_bytes: bytes,
    mask_expand: int = 6,
    mask_feather: int = 8,
) -> bytes:
    img, mask = _decode_inputs(image_bytes, mask_bytes)
    hard_mask, blend_mask = _build_masks(mask, mask_expand, mask_feather)

    patched = _patch_fill(img, hard_mask, blend_mask)
    if patched is None:
        restored = cv2.inpaint(img, hard_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
        patched = _blend_result(img, restored, blend_mask)

    return _encode_png(patched)


def inpaint_opencv(
    image_bytes: bytes,
    mask_bytes: bytes,
    radius: int = 7,
    method: str = "telea",
    mask_expand: int = 8,
    mask_feather: int = 12,
) -> bytes:
    img, mask = _decode_inputs(image_bytes, mask_bytes)
    hard_mask, blend_mask = _build_masks(mask, mask_expand, mask_feather)
    flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
    restored = cv2.inpaint(img, hard_mask, inpaintRadius=radius, flags=flag)
    result = _blend_result(img, restored, blend_mask)
    return _encode_png(result)


def inpaint_lama(
    image_bytes: bytes,
    mask_bytes: bytes,
    mask_expand: int = 8,
    mask_feather: int = 12,
) -> bytes:
    from lama_model import get_lama_inpainter

    img, mask = _decode_inputs(image_bytes, mask_bytes)
    hard_mask, blend_mask = _build_masks(mask, mask_expand, mask_feather)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    inpainter = get_lama_inpainter()
    result_rgb = inpainter(img_rgb, hard_mask)
    result_bgr = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)
    blended_bgr = _blend_result(img, result_bgr, blend_mask)
    return _encode_png(blended_bgr)


def inpaint_image(
    image_bytes: bytes,
    mask_bytes: bytes,
    engine: str = "opencv",
    mask_expand: int = 8,
    mask_feather: int = 12,
) -> bytes:
    if engine == "corner_patch":
        return inpaint_corner_patch(image_bytes, mask_bytes, mask_expand, mask_feather)
    if engine == "lama":
        return inpaint_lama(image_bytes, mask_bytes, mask_expand, mask_feather)
    if engine != "opencv":
        raise ValueError("未知的处理模式。")
    return inpaint_opencv(image_bytes, mask_bytes, mask_expand=mask_expand, mask_feather=mask_feather)

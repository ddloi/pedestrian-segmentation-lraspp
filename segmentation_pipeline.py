"""Tiện ích tiền xử lý, hậu xử lý và suy luận ONNX dùng chung cho demo LR-ASPP.

Giữ nguyên toàn bộ phép toán số học khớp với quy trình chuẩn hóa ImageNet và ngưỡng 0,5
của notebook huấn luyện (`pedestrian-segmentation-lraspp.ipynb`) và máy chủ web (`app.py`).
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

IMG_SIZE = 384
THRESHOLD = 0.5
MAX_SIDE = 1280

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def to_rgb(img: Image.Image) -> Image.Image:
    """Xoay ảnh theo EXIF và ghép kênh trong suốt (nếu có) lên nền trắng để thành RGB."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(rgba)
        return bg.convert("RGB")
    return img.convert("RGB")


def limit_image_side(img: Image.Image, max_side: int = MAX_SIDE) -> Image.Image:
    """Thu nhỏ ảnh giữ nguyên tỉ lệ nếu cạnh lớn nhất vượt `max_side`."""
    if max(img.size) > max_side:
        resized = img.copy()
        resized.thumbnail((max_side, max_side), Image.LANCZOS)
        return resized
    return img


def preprocess(img: Image.Image, img_size: int = IMG_SIZE) -> np.ndarray:
    """Resize song tuyến về `img_size x img_size`, chuẩn hóa ImageNet, trả về NCHW float32."""
    x = np.asarray(img.resize((img_size, img_size), Image.BILINEAR), dtype=np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)[None]


def run_onnx(session, x: np.ndarray) -> np.ndarray:
    """Chạy suy luận ONNX Runtime với tensor NCHW và trả về bản đồ xác suất 2D."""
    return session.run(None, {"input": x})[0][0, 0]


def resize_prob(prob_small: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Phóng/thu bản đồ xác suất 2D về kích thước ảnh `(width, height)` bằng nội suy song tuyến."""
    return np.asarray(Image.fromarray(prob_small).resize(size, Image.BILINEAR))


def prob_to_uint8(prob: np.ndarray) -> np.ndarray:
    """Lượng tử hóa bản đồ xác suất [0, 1] sang uint8 [0, 255] dùng để mã hóa PNG."""
    return np.clip(prob * 255 + 0.5, 0, 255).astype(np.uint8)


def prob_to_mask(prob: np.ndarray, threshold: float = THRESHOLD) -> np.ndarray:
    """Áp ngưỡng xác suất thành mặt nạ nhị phân boolean (`prob > threshold`)."""
    return prob > threshold


def compute_fg_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Tính IoU lớp tiền cảnh (người đi bộ) giữa hai mặt nạ boolean."""
    pred_b = np.asarray(pred, dtype=bool)
    gt_b = np.asarray(gt, dtype=bool)
    return float((pred_b & gt_b).sum() / max((pred_b | gt_b).sum(), 1))

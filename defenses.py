import cv2
import numpy as np
import torch


DEFENSE_NAMES = [
    "identity",
    "gaussian_blur_3x3",
    "median_filter_3x3",
    "gaussian_blur_5x5",
    "jpeg_compression_q75",
    "bilateral_filter",
    "bit_depth_reduction_4bit",
    "clahe",
]


def apply_defense(image_tensor, action_id):
    """Apply a defense operation to an image tensor.

    Args:
        image_tensor: (3, H, W) tensor in [0, 1] range.
        action_id: integer 0-7 selecting the defense operation.

    Returns:
        Defended image tensor (3, H, W) in [0, 1] range.
    """
    if action_id == 0:
        return image_tensor  # identity / stop

    device = image_tensor.device
    # Convert to numpy HWC uint8 for OpenCV operations
    img = image_tensor.detach().cpu().numpy().transpose(1, 2, 0)  # (H, W, 3)
    img_uint8 = np.clip(img * 255, 0, 255).astype(np.uint8)

    if action_id == 1:
        img_uint8 = _gaussian_blur(img_uint8, ksize=3)
    elif action_id == 2:
        img_uint8 = _median_filter(img_uint8, ksize=3)
    elif action_id == 3:
        img_uint8 = _gaussian_blur(img_uint8, ksize=5)
    elif action_id == 4:
        img_uint8 = _jpeg_compression(img_uint8, quality=75)
    elif action_id == 5:
        img_uint8 = _bilateral_filter(img_uint8)
    elif action_id == 6:
        img_uint8 = _bit_depth_reduction(img_uint8)
    elif action_id == 7:
        img_uint8 = _clahe(img_uint8)
    else:
        raise ValueError(f"Unknown action_id: {action_id}")

    # Convert back to tensor
    img_float = img_uint8.astype(np.float32) / 255.0
    result = torch.from_numpy(img_float.transpose(2, 0, 1)).to(device)
    return result


def get_defense_name(action_id):
    return DEFENSE_NAMES[action_id]


def _gaussian_blur(img, ksize=3):
    return cv2.GaussianBlur(img, (ksize, ksize), 0)


def _median_filter(img, ksize=3):
    return cv2.medianBlur(img, ksize)


def _jpeg_compression(img, quality=75):
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, encoded = cv2.imencode(".jpg", img, encode_param)
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    # OpenCV decodes as BGR, convert back to RGB
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


def _bilateral_filter(img):
    return cv2.bilateralFilter(img, d=5, sigmaColor=75, sigmaSpace=75)


def _bit_depth_reduction(img):
    return (img >> 4) << 4


def _clahe(img):
    # Apply CLAHE to each channel independently (images are grayscale
    # duplicated to 3 channels, but handle general case)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    channels = cv2.split(img)
    enhanced = [clahe.apply(ch) for ch in channels]
    return cv2.merge(enhanced)

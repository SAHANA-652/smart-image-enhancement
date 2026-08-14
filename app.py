"""
Smart Image Enhancement — adaptive denoise / histogram equalization / sharpening.

Heuristics (tunable): noise in flat regions, RMS contrast, Laplacian variance (sharpness).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB


@dataclass
class AnalysisResult:
    noise_std: float
    rms_contrast: float
    laplacian_var: float
    is_noisy: bool
    is_low_contrast: bool
    is_blurred: bool


def _to_bgr_uint8(image: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError("empty image")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def estimate_noise_in_flat_regions(gray: np.ndarray) -> float:
    """Std of (I - blur) in low-gradient pixels — higher suggests more noise."""
    g = gray.astype(np.float32)
    blur = cv2.GaussianBlur(g, (5, 5), 0)
    residual = g - blur
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    flat = mag < np.percentile(mag, 35)
    if flat.sum() < 64:
        return float(np.std(residual))
    return float(np.std(residual[flat]))


def rms_contrast(gray: np.ndarray) -> float:
    m = float(np.mean(gray)) + 1e-6
    return float(np.std(gray) / m)


def laplacian_sharpness(gray: np.ndarray) -> float:
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def analyze_image(bgr: np.ndarray) -> AnalysisResult:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    scale = max(h, w)
    # Normalize blur metric roughly across resolutions
    lap = laplacian_sharpness(gray)
    lap_norm = lap * (512.0 / max(scale, 1)) ** 2

    noise_std = estimate_noise_in_flat_regions(gray)
    contrast = rms_contrast(gray)

    # Thresholds tuned for typical phone / web photos (uint8)
    is_noisy = noise_std > 4.5
    is_low_contrast = contrast < 0.22 or float(np.std(gray)) < 28.0
    is_blurred = lap_norm < 120.0

    return AnalysisResult(
        noise_std=noise_std,
        rms_contrast=contrast,
        laplacian_var=lap,
        is_noisy=is_noisy,
        is_low_contrast=is_low_contrast,
        is_blurred=is_blurred,
    )


def denoise_bgr(img: np.ndarray) -> np.ndarray:
    if img.shape[2] == 1:
        return cv2.fastNlMeansDenoising(img, None, 8, 7, 21)
    return cv2.fastNlMeansDenoisingColored(img, None, 6, 6, 7, 21)


def histogram_equalize_bgr(img: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y_eq = cv2.equalizeHist(y)
    merged = cv2.merge([y_eq, cr, cb])
    return cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)


def unsharp_mask_bgr(img: np.ndarray, sigma: float = 1.2, amount: float = 1.15) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    sharp = cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)
    return np.clip(sharp, 0, 255).astype(np.uint8)


def enhance_pipeline(bgr: np.ndarray, ar: AnalysisResult) -> tuple[np.ndarray, dict[str, bool]]:
    out = bgr.copy()
    applied = {"denoise": False, "equalize": False, "sharpen": False}

    if ar.is_noisy:
        out = denoise_bgr(out)
        applied["denoise"] = True

    if ar.is_low_contrast:
        out = histogram_equalize_bgr(out)
        applied["equalize"] = True

    if ar.is_blurred:
        out = unsharp_mask_bgr(out)
        applied["sharpen"] = True

    return out, applied


def image_to_jpeg_base64(bgr: np.ndarray, quality: int = 92) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("encode failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process():
    if "image" not in request.files:
        return jsonify({"error": "missing file field `image`"}), 400
    f = request.files["image"]
    if not f or f.filename == "":
        return jsonify({"error": "no file selected"}), 400

    raw = f.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        return jsonify({"error": "could not decode image"}), 400

    try:
        bgr = _to_bgr_uint8(img)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    analysis = analyze_image(bgr)
    enhanced, applied = enhance_pipeline(bgr, analysis)

    metrics = [
        {"label": "Noise residual (flat regions, σ)", "value": f"{analysis.noise_std:.2f}"},
        {"label": "RMS contrast (σ / μ)", "value": f"{analysis.rms_contrast:.3f}"},
        {"label": "Laplacian variance (sharpness)", "value": f"{analysis.laplacian_var:.1f}"},
        {"label": "Flags: noisy / low contrast / blurred", "value": f"{analysis.is_noisy} / {analysis.is_low_contrast} / {analysis.is_blurred}"},
    ]

    payload = {
        "image_base64": image_to_jpeg_base64(enhanced),
        "applied": applied,
        "metrics": metrics,
    }
    return jsonify(payload)


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)

"""
common/filters_image.py
-----------------------
Simple image quality filters for SFT assembly. PIL + numpy only (no torch).

check_image(path_or_pil) -> dict:
  {ok: bool, reason: str|None, w, h, mode}
Rejection reasons:
  - broken            : cannot open/decode
  - too_small         : min(w,h) < min_side  OR  w*h < min_pixels
  - aspect            : aspect ratio beyond [1/max_ar, max_ar]
  - pure_color        : near-single-color (low pixel std / dominant-color fraction high)
  - blurry            : variance-of-Laplacian below threshold (out of focus / low detail)
Transparency: detected and (by default) flattened onto white -> returned in `flattened`.
"""
from __future__ import annotations
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = 200_000_000  # avoid decompression-bomb DoS but allow large

def _laplacian_var(gray: np.ndarray) -> float:
    g = gray.astype(np.float32)
    lap = (-4*g
           + np.roll(g, 1, 0) + np.roll(g, -1, 0)
           + np.roll(g, 1, 1) + np.roll(g, -1, 1))
    lap = lap[1:-1, 1:-1]
    return float(lap.var())

def load_rgb(path, flatten_alpha=True, bg=(255, 255, 255)):
    """Open image, apply EXIF orientation, flatten alpha onto bg, return (PIL.RGB, had_alpha)."""
    from PIL import ImageOps
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    had_alpha = im.mode in ("RGBA", "LA", "PA") or ("transparency" in im.info)
    if had_alpha and flatten_alpha:
        im = im.convert("RGBA")
        canvas = Image.new("RGBA", im.size, bg + (255,))
        canvas.alpha_composite(im)
        im = canvas.convert("RGB")
    else:
        im = im.convert("RGB")
    return im, had_alpha

def check_image(path, *, min_side=32, min_pixels=4096, max_ar=5.0,
                pure_std=6.0, dominant_frac=0.985, blur_var=12.0,
                analyze_max=256):
    """Validate one image. Returns dict with ok/reason + metadata."""
    out = {"ok": False, "reason": None, "w": 0, "h": 0, "mode": None,
           "had_alpha": False, "transparent_frac": 0.0, "lap_var": 0.0}
    # 1) decodable?
    try:
        with Image.open(path) as probe:
            probe.verify()                      # header/integrity check
    except Exception as e:
        out["reason"] = "broken"; return out
    try:
        im, had_alpha = load_rgb(path, flatten_alpha=False)
    except Exception:
        out["reason"] = "broken"; return out
    w, h = im.size
    out.update(w=w, h=h, mode=im.mode, had_alpha=had_alpha)
    # 2) size
    if min(w, h) < min_side or w*h < min_pixels:
        out["reason"] = "too_small"; return out
    # 3) aspect ratio
    ar = max(w/h, h/w)
    if ar > max_ar:
        out["reason"] = "aspect"; return out
    # transparency fraction (on original alpha if any)
    if had_alpha:
        try:
            a = np.asarray(Image.open(path).convert("RGBA"))[..., 3]
            out["transparent_frac"] = float((a < 16).mean())
        except Exception:
            pass
    # downscale for cheap analysis
    small = im.copy(); small.thumbnail((analyze_max, analyze_max))
    arr = np.asarray(small.convert("RGB"))
    gray = arr.mean(axis=2)
    # 4) pure / near-single color
    std = float(arr.reshape(-1, 3).std(axis=0).mean())
    # dominant color fraction via coarse quantization
    q = (arr // 32).reshape(-1, 3)
    _, counts = np.unique(q, axis=0, return_counts=True)
    dom = float(counts.max() / q.shape[0])
    if std < pure_std or dom > dominant_frac:
        out["reason"] = "pure_color"; return out
    # 5) blur / clarity (variance of Laplacian)
    lv = _laplacian_var(gray)
    out["lap_var"] = lv
    if lv < blur_var:
        out["reason"] = "blurry"; return out
    out["ok"] = True
    return out

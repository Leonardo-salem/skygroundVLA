"""Colour names for objects seen from above, from their pixels: the words a sentence uses for them (D5)."""

import numpy as np

# hue ranges in degrees, upper bounds, for saturated colours; crimson (about 345) counts as red
HUES = [
    (15, "red"),
    (40, "orange"),
    (70, "yellow"),
    (170, "green"),
    (260, "blue"),
    (290, "purple"),
    (330, "pink"),
    (360, "red"),
]
COLOURED = 0.25  # share of strongly coloured pixels that makes an object "coloured"


def _hsv(px: np.ndarray) -> np.ndarray:
    """N x 3 RGB in 0-1 to N x 3 HSV (hue in degrees)."""
    mx, mn = px.max(1), px.min(1)
    d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-9), 0)
    r, g, b = px.T
    h = np.where(
        mx == r,
        (g - b) / np.maximum(d, 1e-9) % 6,
        np.where(mx == g, (b - r) / np.maximum(d, 1e-9) + 2, (r - g) / np.maximum(d, 1e-9) + 4),
    )
    return np.stack([np.where(d > 0, h * 60, 0), s, mx], 1)


def features(pixels: np.ndarray) -> dict:
    """Share of strongly coloured pixels, their median hue, and the median saturation and brightness of all pixels."""
    hsv = _hsv(np.asarray(pixels, dtype=float).reshape(-1, 3) / 255.0)
    strong = (hsv[:, 1] > 0.35) & (hsv[:, 2] > 0.2)
    hue = float((np.median((hsv[strong, 0] + 180) % 360) - 180) % 360) if strong.any() else None
    return {
        "strong": float(strong.mean()),
        "hue": hue,
        "s": float(np.median(hsv[:, 1])),
        "v": float(np.median(hsv[:, 2])),
    }


def clear(f: dict) -> str | None:
    """A colour word only when it is clear-cut, from features(): red, dark blue (called "blue") or white; None for
    the in-between cars (silver with a blue tint, dark red in shade) that a person might name differently. Thresholds
    set from AirSimNH's cars by eye (#109)."""
    if f["hue"] is not None and f["strong"] >= 0.45 and (f["hue"] >= 330 or f["hue"] < 15):
        return "red"
    if f["hue"] is not None and f["strong"] >= 0.55 and f["s"] >= 0.45 and 200 <= f["hue"] < 240:
        return "blue"
    if f["strong"] <= 0.15 and f["s"] <= 0.13 and f["v"] >= 0.75:
        return "white"
    return None


def name(pixels: np.ndarray) -> str:
    """The colour word for an object's pixels (N x 3, RGB 0-255). If at least a quarter of them are strongly coloured,
    the median hue of those names it (a red car with a white roof is red); otherwise its median brightness does:
    black, grey or white."""
    hsv = _hsv(np.asarray(pixels, dtype=float).reshape(-1, 3) / 255.0)
    strong = (hsv[:, 1] > 0.35) & (hsv[:, 2] > 0.2)
    if strong.mean() >= COLOURED:
        # circular median of the hue: rotate so that red sits away from the 0/360 seam
        hue = (np.median((hsv[strong, 0] + 180) % 360) - 180) % 360
        return next(word for bound, word in HUES if hue < bound)
    v = np.median(hsv[:, 2])
    return "black" if v < 0.3 else "white" if v > 0.7 else "grey"

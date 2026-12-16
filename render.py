"""Rendering di finestre EEG come immagini cliniche + augment "foto".

Montaggio: 18 derivazioni longitudinali bipolari (doppia banana, ordine LB-18.3).
Input: array 19 canali nell'ordine CH19, in µV.
"""
from __future__ import annotations

import io
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageEnhance

CH19 = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
        "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"]
_I = {c: i for i, c in enumerate(CH19)}
LB18 = [("Fp1", "F7"), ("F7", "T3"), ("T3", "T5"), ("T5", "O1"),
        ("Fp2", "F8"), ("F8", "T4"), ("T4", "T6"), ("T6", "O2"),
        ("Fp1", "F3"), ("F3", "C3"), ("C3", "P3"), ("P3", "O1"),
        ("Fp2", "F4"), ("F4", "C4"), ("C4", "P4"), ("P4", "O2"),
        ("Fz", "Cz"), ("Cz", "Pz")]
LB18_NAMES = [f"{a}-{b}" for a, b in LB18]
_A = np.array([_I[a] for a, _ in LB18])
_B = np.array([_I[b] for _, b in LB18])


def bipolar(x19: np.ndarray) -> np.ndarray:
    return x19[_A] - x19[_B]


def _font(size: int):
    # font incluso accanto al codice: immagini identiche su Windows, Kaggle e Colab
    for name in (str(Path(__file__).with_name("DejaVuSans.ttf")), "DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_waveform(bip: np.ndarray, sfreq: float, scale_uv: float, size=(896, 896),
                    label_w: int = 78, gap_px: float | None = None, line_w: int = 1,
                    grid: bool = True, hl: tuple | None = None) -> Image.Image:
    """Traccia 18 canali impilati. scale_uv = ampiezza (µV) corrispondente a 1 spaziatura tra canali."""
    W, H = size
    n_ch, n = bip.shape
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    plot_w = W - label_w - 8
    top, bottom = 16, H - 22
    pitch = (bottom - top) / n_ch
    gap_px = gap_px or pitch
    font = _font(max(10, int(pitch * 0.38)))
    secs = n / sfreq
    if hl is not None:  # zona da valutare evidenziata (es. 4 s centrali di 12 s)
        x0, x1 = (label_w + t / secs * plot_w for t in hl)
        d.rectangle([x0, top - 6, x1, bottom + 4], fill=(255, 246, 200))
    if grid:
        for s in range(int(math.floor(secs)) + 1):
            x = label_w + s / secs * plot_w
            d.line([(x, top - 6), (x, bottom + 4)], fill=(205, 205, 205), width=1)
            d.text((x - 3, bottom + 6), f"{s}", fill=(90, 90, 90), font=_font(11))
    xs = label_w + np.arange(n) / max(n - 1, 1) * plot_w
    for k in range(n_ch):
        y0 = top + (k + 0.5) * pitch
        y = y0 - np.clip(bip[k] / scale_uv, -2.5, 2.5) * gap_px
        pts = list(zip(xs.tolist(), y.tolist()))
        d.line(pts, fill=(0, 0, 0), width=line_w)
        d.text((4, y0 - font.size / 2), LB18_NAMES[k], fill=(0, 0, 120), font=font)
    return img


# ---------------- augment "foto di schermo / carta" ----------------
def _perspective_coeffs(src, dst):
    m = []
    for (x, y), (u, v) in zip(dst, src):
        m.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        m.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    A = np.array(m, dtype=float)
    b = np.array(src, dtype=float).reshape(8)
    return np.linalg.lstsq(A, b, rcond=None)[0].tolist()


def photo_augment(img: Image.Image, rng: random.Random | None = None, strength: float = 1.0) -> Image.Image:
    """Simula foto di monitor o di carta: prospettiva, rotazione, sfondo, moiré, riflessi, sfocatura, JPEG."""
    rng = rng or random.Random()
    W, H = img.size
    s = strength
    # monitor/carta: tinta e contrasto
    if rng.random() < 0.5:  # schermo
        arr = np.asarray(img).astype(np.float32)
        tint = np.array([rng.uniform(0.85, 1.0), rng.uniform(0.9, 1.0), rng.uniform(0.95, 1.05)])
        arr = arr * tint
        # moiré: interferenza sinusoidale
        if rng.random() < 0.7:
            yy, xx = np.mgrid[0:H, 0:W]
            f = rng.uniform(0.15, 0.45)
            ang = rng.uniform(0, math.pi)
            moire = np.sin(f * (xx * math.cos(ang) + yy * math.sin(ang)))
            arr += (moire[..., None] * rng.uniform(3, 14) * s)
    else:  # carta
        arr = np.asarray(img).astype(np.float32)
        paper = np.array([rng.uniform(235, 255), rng.uniform(230, 250), rng.uniform(215, 240)])
        arr = np.where(arr > 200, paper, arr)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    # bordo/sfondo + prospettiva
    pad = int(0.12 * W)
    bg_col = tuple(int(rng.uniform(10, 90)) for _ in range(3))
    canvas = Image.new("RGB", (W + 2 * pad, H + 2 * pad), bg_col)
    canvas.paste(img, (pad, pad))
    CW, CH_ = canvas.size
    j = 0.07 * s
    dst = [(pad + rng.uniform(-j, j) * W, pad + rng.uniform(-j, j) * H),
           (pad + W + rng.uniform(-j, j) * W, pad + rng.uniform(-j, j) * H),
           (pad + W + rng.uniform(-j, j) * W, pad + H + rng.uniform(-j, j) * H),
           (pad + rng.uniform(-j, j) * W, pad + H + rng.uniform(-j, j) * H)]
    src = [(pad, pad), (pad + W, pad), (pad + W, pad + H), (pad, pad + H)]
    coeffs = _perspective_coeffs(src, dst)
    canvas = canvas.transform((CW, CH_), Image.PERSPECTIVE, coeffs, Image.BICUBIC, fillcolor=bg_col)
    canvas = canvas.rotate(rng.uniform(-4, 4) * s, resample=Image.BICUBIC, fillcolor=bg_col)
    # ritaglio attorno al contenuto
    m = int(pad * rng.uniform(0.2, 0.8))
    canvas = canvas.crop((m, m, CW - m, CH_ - m))
    # riflesso
    if rng.random() < 0.5:
        arr = np.asarray(canvas).astype(np.float32)
        h, w = arr.shape[:2]
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        r = rng.uniform(0.15, 0.5) * max(h, w)
        yy, xx = np.mgrid[0:h, 0:w]
        g = np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r)))
        arr += g[..., None] * rng.uniform(20, 70) * s
        canvas = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    # luminosità / contrasto / sfocatura / rumore
    canvas = ImageEnhance.Brightness(canvas).enhance(rng.uniform(0.75, 1.15))
    canvas = ImageEnhance.Contrast(canvas).enhance(rng.uniform(0.75, 1.2))
    if rng.random() < 0.7:
        canvas = canvas.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.3) * s))
    arr = np.asarray(canvas).astype(np.float32)
    arr += np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(1, 6) * s, arr.shape)
    canvas = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    canvas = canvas.resize((W, H), Image.BICUBIC)
    buf = io.BytesIO()
    canvas.save(buf, "JPEG", quality=int(rng.uniform(45, 90)))
    buf.seek(0)
    return Image.open(buf).convert("RGB")

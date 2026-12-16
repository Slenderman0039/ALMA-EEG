"""Milestone 2: stili grafici multipli dei programmi EEG + foto simulate v2 (tarate su foto vere di monitor).

render.py resta invariato (riproducibilità M1). Qui:
  - random_style(rng, split): stile casuale; split="train" o "heldout" (combinazioni mai viste in addestramento, per il test)
  - render_styled(bip, sfreq, scale_uv, size, style): disegno con lo stile scelto
  - photo_augment_v2(img, rng): foto di schermo realistica (scena, cornice, prospettiva forte, moiré a colori, riflessi)
"""
from __future__ import annotations

import io
import math
import random

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from render import LB18_NAMES, _font, _perspective_coeffs

# Palette: (sfondo, traccia, etichette, griglia). Le ultime due sono riservate al test (mai viste in addestramento).
PALETTES_TRAIN = [
    ((255, 255, 255), (0, 0, 0), (0, 0, 120), (205, 205, 205)),        # stile M1
    ((250, 248, 240), (20, 20, 20), (60, 60, 60), (220, 210, 190)),     # carta crema
    ((255, 255, 255), (0, 40, 160), (0, 0, 0), (200, 220, 240)),        # tracce blu
    ((12, 16, 20), (225, 225, 225), (180, 200, 220), (55, 65, 75)),     # scuro, tracce chiare
    ((245, 250, 245), (0, 90, 40), (30, 30, 30), (200, 225, 200)),      # tracce verdi
    ((255, 255, 255), (90, 90, 90), (90, 90, 90), (235, 235, 235)),     # grigio tenue
]
PALETTES_HELDOUT = [
    ((0, 0, 0), (60, 230, 90), (60, 230, 90), (30, 60, 30)),            # "monitor fosfori verdi"
    ((240, 244, 250), (150, 20, 20), (20, 20, 90), (210, 215, 235)),    # tracce rosse su azzurro
]
CHAIN_COLORS = [(0, 70, 170), (170, 30, 30), (0, 110, 60), (120, 60, 0)]  # una per catena LB-18 (opzione)


def random_style(rng: random.Random, split: str = "train") -> dict:
    pal = rng.choice(PALETTES_HELDOUT if split == "heldout" else PALETTES_TRAIN)
    return {
        "bg": pal[0], "trace": pal[1], "label": pal[2], "grid": pal[3],
        "per_chain": split == "train" and rng.random() < 0.15,
        "line_w": rng.choice([1, 1, 1, 2]),
        "grid_mode": rng.choice(["sec", "sec", "half", "none"]),
        "label_w": rng.randint(60, 110),
        "label_scale": rng.uniform(0.32, 0.46),
        "header": rng.random() < 0.5,
        "time_axis": rng.random() < 0.7,
        "gain_jitter": rng.uniform(0.75, 1.3),   # sensibilità diversa (µV/mm) tra programmi
        "margin": rng.randint(8, 28),
    }


def render_styled(bip: np.ndarray, sfreq: float, scale_uv: float, size=(768, 768), style: dict | None = None,
                  rng: random.Random | None = None) -> Image.Image:
    st = style or random_style(rng or random.Random(0))
    W, H = size
    n_ch, n = bip.shape
    img = Image.new("RGB", size, st["bg"])
    d = ImageDraw.Draw(img)
    top = st["margin"] + (int(H * 0.05) if st["header"] else 0)
    bottom = H - st["margin"] - (16 if st["time_axis"] else 0)
    label_w = st["label_w"]
    plot_w = W - label_w - st["margin"]
    pitch = (bottom - top) / n_ch
    font = _font(max(9, int(pitch * st["label_scale"])))
    secs = n / sfreq
    if st["header"]:
        r = random.Random(int(abs(bip[0, :50]).sum() * 1000) % (1 << 30))
        d.rectangle([0, 0, W, top - 6], fill=tuple(max(0, c - 18) if sum(st["bg"]) > 380 else min(255, c + 25) for c in st["bg"]))
        d.text((8, 4), f"{r.choice(['EEG', 'Routine', 'Video-EEG', 'Long-term'])}  {r.randint(1, 60):02d}:{r.randint(0, 59):02d}  "
                       f"{r.choice(['7', '10', '15', '20'])} µV/mm  30 mm/s", fill=st["label"], font=_font(max(10, int(H * 0.022))))
    if st["grid_mode"] != "none":
        step = 0.5 if st["grid_mode"] == "half" else 1.0
        k = 0
        while k * step <= secs + 1e-6:
            x = label_w + k * step / secs * plot_w
            major = abs((k * step) % 1.0) < 1e-6
            d.line([(x, top - 4), (x, bottom + 2)], fill=st["grid"] if major else tuple((a + b) // 2 for a, b in zip(st["grid"], st["bg"])), width=1)
            if st["time_axis"] and major:
                d.text((x - 3, bottom + 3), f"{int(k * step)}", fill=st["label"], font=_font(11))
            k += 1
    xs = label_w + np.arange(n) / max(n - 1, 1) * plot_w
    gain = pitch * st["gain_jitter"]
    for c in range(n_ch):
        y0 = top + (c + 0.5) * pitch
        y = y0 - np.clip(bip[c] / scale_uv, -2.5, 2.5) * gain
        col = CHAIN_COLORS[min(c // 4, 3)] if st["per_chain"] else st["trace"]
        d.line(list(zip(xs.tolist(), y.tolist())), fill=col, width=st["line_w"])
        d.text((4, y0 - font.size / 2), LB18_NAMES[c], fill=st["label"], font=font)
    return img


# ------------------------------------------------------------------------------- foto v2
def _rgb_moire(h, w, rng, amp):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = np.zeros((h, w, 3), np.float32)
    base_f, ang = rng.uniform(0.08, 0.5), rng.uniform(0, math.pi)
    for ch in range(3):  # sottopixel R/G/B: frequenze e fasi leggermente diverse -> frange colorate
        f = base_f * rng.uniform(0.9, 1.1)
        a = ang + rng.uniform(-0.15, 0.15)
        out[..., ch] = np.sin(f * (xx * math.cos(a) + yy * math.sin(a)) + rng.uniform(0, 6.28))
    return out * amp


def photo_augment_v2(img: Image.Image, rng: random.Random | None = None) -> Image.Image:
    """Foto di un monitor con telefono: la pagina occupa ~35-80% dell'inquadratura, cornice scura, scena intorno,
    prospettiva forte, moiré a colori, riflessi, sfocatura, rumore e JPEG. Tarata sulle foto reali della sessione 2026-12-15."""
    rng = rng or random.Random()
    W, H = img.size
    arr = np.asarray(img).astype(np.float32)
    if rng.random() < 0.85:  # moiré a colori dello schermo
        arr += _rgb_moire(H, W, rng, rng.uniform(4, 22))
    arr *= np.array([rng.uniform(0.85, 1.0), rng.uniform(0.9, 1.02), rng.uniform(0.95, 1.08)])
    page = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    # monitor: cornice scura attorno alla pagina
    bez = int(rng.uniform(0.01, 0.06) * W)
    mon = Image.new("RGB", (W + 2 * bez, H + 2 * bez), tuple(int(rng.uniform(5, 45)) for _ in range(3)))
    mon.paste(page, (bez, bez))
    # scena: la pagina occupa una frazione casuale dell'inquadratura
    frac = rng.uniform(0.35, 0.85)
    SW, SH = int(mon.width / frac), int(mon.height / frac)
    top_c = np.array([rng.uniform(0, 90) for _ in range(3)])
    bot_c = np.array([rng.uniform(0, 140) for _ in range(3)])
    grad = np.linspace(0, 1, SH)[:, None, None]
    scene = (top_c * (1 - grad) + bot_c * grad) * np.ones((SH, SW, 3))
    scene += np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(2, 10), scene.shape)
    canvas = Image.fromarray(np.clip(scene, 0, 255).astype(np.uint8))
    ox, oy = int(rng.uniform(0.05, 0.95) * (SW - mon.width)), int(rng.uniform(0.05, 0.95) * (SH - mon.height))
    canvas.paste(mon, (ox, oy))
    # prospettiva forte (angoli del monitor spostati fino al 15%)
    j = rng.uniform(0.02, 0.15)
    mw, mh = mon.size
    src = [(ox, oy), (ox + mw, oy), (ox + mw, oy + mh), (ox, oy + mh)]
    dst = [(x + rng.uniform(-j, j) * mw, y + rng.uniform(-j, j) * mh) for x, y in src]
    canvas = canvas.transform(canvas.size, Image.PERSPECTIVE, _perspective_coeffs(src, dst), Image.BICUBIC)
    canvas = canvas.rotate(rng.uniform(-8, 8), resample=Image.BICUBIC, expand=False)
    if rng.random() < 0.6:  # riflesso della stanza
        a = np.asarray(canvas).astype(np.float32)
        h, w = a.shape[:2]
        cy, cx, r = rng.uniform(0, h), rng.uniform(0, w), rng.uniform(0.1, 0.45) * max(h, w)
        yy, xx = np.mgrid[0:h, 0:w]
        a += np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r)))[..., None] * rng.uniform(15, 60)
        canvas = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    canvas = ImageEnhance.Brightness(canvas).enhance(rng.uniform(0.7, 1.15))
    canvas = ImageEnhance.Contrast(canvas).enhance(rng.uniform(0.75, 1.25))
    if rng.random() < 0.8:
        canvas = canvas.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.6)))
    a = np.asarray(canvas).astype(np.float32)
    a += np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(1, 7), a.shape)
    canvas = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    # come lo vede il modello: l'app ritaglia lo schermo con probabilità alta, altrimenti foto intera
    if rng.random() < 0.6:
        pad = int(rng.uniform(0.0, 0.08) * mw)
        canvas = canvas.crop((max(0, ox - pad), max(0, oy - pad), min(SW, ox + mw + pad), min(SH, oy + mh + pad)))
    canvas = canvas.resize((W, H), Image.BICUBIC)
    buf = io.BytesIO()
    canvas.save(buf, "JPEG", quality=int(rng.uniform(40, 92)))
    buf.seek(0)
    return Image.open(buf).convert("RGB")

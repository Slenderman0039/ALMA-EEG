"""Ingresso immagini: decodifica foto/PDF, ritaglio, controllo qualità, suddivisione in tratti per il modello."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

SIZE = (768, 768)                     # dimensione usata in addestramento
IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}

try:  # foto iPhone (HEIC/HEIF): plugin per Pillow; l'orientamento EXIF viene applicato all'apertura
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:  # senza plugin i file HEIC danno un errore chiaro "formato non leggibile"
    pass
MIN_SIDE = 400                        # sotto: troppo piccola per leggere 18 canali
SHARP_MIN = 40.0                      # varianza del Laplaciano (scala 1024 px): sotto = sfocata
BRIGHT_MIN = 50.0                     # sotto: immagine troppo scura
CONTRAST_MIN = 12.0                   # dev. std dei grigi sotto: immagine slavata/senza contrasto
ROT_RATIO = 1.25                      # variazione tra colonne > 1,25 x tra righe -> tracce verticali


class InputError(Exception):
    """Errore d'ingresso con messaggio per l'utente (IT/EN) e codice stabile."""

    def __init__(self, code: str, it: str, en: str):
        super().__init__(en)
        self.code, self.it, self.en = code, it, en


def _ext(filename: str) -> str:
    i = filename.rfind(".")
    return filename[i:].lower() if i >= 0 else ""


def decode(data: bytes, filename: str, max_pages: int = 10) -> list[Image.Image]:
    ext = _ext(filename)
    if ext == ".pdf":
        return _decode_pdf(data, max_pages)
    if ext not in IMG_EXT:
        raise InputError("unsupported", f"Formato '{ext or '?'}' non supportato. Usa una foto (JPG/PNG), un PDF o un file EDF.",
                         f"Unsupported format '{ext or '?'}'. Use a photo (JPG/PNG), a PDF or an EDF file.")
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)  # foto da telefono: rispetta l'orientamento
        return [img.convert("RGB")]
    except (UnidentifiedImageError, OSError, ValueError):
        raise InputError("unreadable", "Il file non è un'immagine leggibile o è danneggiato.",
                         "The file is not a readable image or is damaged.")


def _decode_pdf(data: bytes, max_pages: int) -> list[Image.Image]:
    import pymupdf
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception:
        raise InputError("unreadable", "Il PDF non è leggibile o è danneggiato.", "The PDF is unreadable or damaged.")
    if doc.page_count == 0:
        raise InputError("empty", "Il PDF non contiene pagine.", "The PDF has no pages.")
    out = []
    for page in list(doc)[:max_pages]:
        pix = page.get_pixmap(dpi=200)
        out.append(Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB"))
    doc.close()
    return out


def crop(img: Image.Image, box: tuple[float, float, float, float] | None) -> Image.Image:
    """box = (x0, y0, x1, y1) in frazioni 0..1 dell'immagine."""
    if not box:
        return img
    x0, y0, x1, y1 = (min(max(float(v), 0.0), 1.0) for v in box)
    if x1 - x0 < 0.05 or y1 - y0 < 0.05:
        raise InputError("crop", "La zona selezionata è troppo piccola.", "The selected area is too small.")
    w, h = img.size
    return img.crop((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)))


def _laplacian_var(img: Image.Image) -> float:
    g = img.convert("L")
    g.thumbnail((1024, 1024))
    a = np.asarray(g, dtype=np.float32)
    lap = (a[1:-1, :-2] + a[1:-1, 2:] + a[:-2, 1:-1] + a[2:, 1:-1] - 4 * a[1:-1, 1:-1])
    return float(lap.var())


def _ink(img: Image.Image) -> np.ndarray:
    """Mappa 'inchiostro' 512x512: alto dove ci sono tracce (gestisce anche sfondo scuro con tracce chiare)."""
    g = np.asarray(img.convert("L").resize((512, 512)), dtype=np.float32)
    return g if g.mean() < 128 else 255.0 - g


def enhance_photo(img: Image.Image, width: int = 1536, thicken: int = 3) -> Image.Image:
    """Foto di schermo/carta -> aspetto da tracciato pulito: riduzione (attenua il moiré), sfondo uniforme,
    tracce scure e ispessite. Non inventa contenuto: solo contrasto e spessore delle linee."""
    from PIL import ImageFilter
    g = img.convert("L")
    if g.width > width:
        g = g.resize((width, max(1, round(g.height * width / g.width))), Image.Resampling.BOX)  # media di area: smorza il moiré
    a = np.asarray(g, dtype=np.float32)
    if a.mean() < 110:  # schermo scuro con tracce chiare -> invertire
        a = 255.0 - a
    bg = np.asarray(Image.fromarray(a.astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=max(8, a.shape[1] // 60))), dtype=np.float32)
    flat = np.clip(a / np.maximum(bg, 1.0), 0, 1.2)            # ~1 sullo sfondo, < 1 sulle tracce
    lo, hi = np.percentile(flat, 0.5), np.percentile(flat, 60)
    out = np.clip((flat - lo) / max(hi - lo, 1e-3), 0, 1) ** 1.8  # tracce verso il nero, sfondo bianco
    res = Image.fromarray((out * 255).astype(np.uint8))
    if thicken > 1:
        res = res.filter(ImageFilter.MinFilter(thicken))       # ispessisce le linee scure (come nel rendering)
    return res.convert("RGB")


def _order(pts: np.ndarray) -> np.ndarray:
    """4 angoli -> ordine alto-sx, alto-dx, basso-dx, basso-sx."""
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]])


def rectify(img: Image.Image, min_frac: float = 0.15) -> Image.Image | None:
    """Foto di schermo/foglio -> pagina raddrizzata (prospettiva corretta). None se la pagina non si trova.
    Cerca la regione chiara più grande (pagina su sfondo scuro), la approssima a un quadrilatero e la 'stira'."""
    import cv2
    rgb = np.asarray(img.convert("RGB"))
    k = 900 / max(rgb.shape[:2])
    small = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else rgb.copy()
    k = min(k, 1.0)
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    otsu, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    tot = g.shape[0] * g.shape[1]
    best = None  # (area, quad): quadrilatero più grande e "pieno" (la pagina, non pagina+muro)
    for t in sorted({int(otsu), 170, 200, 225}):
        m = cv2.morphologyEx((g > t).astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cs, key=cv2.contourArea, reverse=True)[:3]:
            a = cv2.contourArea(c)
            if a < min_frac * tot:
                break
            hull = cv2.convexHull(c)
            q = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True).reshape(-1, 2)
            if len(q) != 4:
                continue
            if a / max(cv2.contourArea(q.astype(np.float32)), 1) < 0.85:  # forma non rettangolare (muro, mobili)
                continue
            if best is None or a > best[0]:
                best = (a, q)
    if best is None:
        return None
    src = _order(np.float32(best[1]) / k)
    w = int(max(np.linalg.norm(src[1] - src[0]), np.linalg.norm(src[2] - src[3])))
    h = int(max(np.linalg.norm(src[3] - src[0]), np.linalg.norm(src[2] - src[1])))
    if w < 200 or h < 150 or not 1.1 < w / h < 3.2:
        return None
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    out = cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(src, dst), (w, h), flags=cv2.INTER_CUBIC)
    if out.mean() < 120:  # non è una pagina chiara
        return None
    return Image.fromarray(out)


def is_vertical(img: Image.Image) -> bool:
    """True se le tracce sembrano verticali (pagina ruotata di 90°): l'inchiostro varia più tra colonne che tra righe."""
    ink = _ink(img)
    return bool(ink.mean(0).std() > ROT_RATIO * ink.mean(1).std())


def rotate(img: Image.Image, clockwise: int) -> Image.Image:
    """Rotazione scelta dall'utente (0/90/180/270 gradi in senso orario)."""
    k = int(clockwise) % 360
    if k not in (0, 90, 180, 270):
        raise InputError("rotate", "Rotazione non valida.", "Invalid rotation.")
    return img if k == 0 else img.rotate(-k, expand=True)


def quality(img: Image.Image) -> dict:
    w, h = img.size
    sharp = _laplacian_var(img)
    g = np.asarray(img.convert("L").resize((256, 256)), dtype=np.float32)
    bright, contrast = float(g.mean()), float(g.std())
    warnings = []
    if min(w, h) < MIN_SIDE:
        warnings.append("small")
    if sharp < SHARP_MIN:
        warnings.append("blur")
    if bright < BRIGHT_MIN or contrast < CONTRAST_MIN:  # troppo scura o slavata (lo sfondo bianco di un tracciato è normale)
        warnings.append("exposure")
    if is_vertical(img):
        warnings.append("rotated")
    return {"width": w, "height": h, "sharpness": round(sharp, 1), "brightness": round(bright, 1),
            "ok": not warnings, "warnings": warnings}


def split(img: Image.Image, seconds: float, win_s: float) -> list[tuple[float, float, Image.Image]]:
    """Divide l'immagine (asse x = tempo) in tratti da win_s secondi, passo win_s/2, ultimo allineato alla fine."""
    seconds = float(seconds)
    if seconds <= win_s * 1.05:
        return [(0.0, seconds, img.resize(SIZE, Image.Resampling.LANCZOS))]
    w, h = img.size
    px_s = w / seconds
    starts = list(np.arange(0.0, seconds - win_s + 1e-6, win_s / 2))
    if seconds - (starts[-1] + win_s) > 1e-6:
        starts.append(seconds - win_s)
    out = []
    for s in starts:
        box = (round(s * px_s), 0, round((s + win_s) * px_s), h)
        out.append((float(s), float(s + win_s), img.crop(box).resize(SIZE, Image.Resampling.LANCZOS)))
    return out


def to_png(img: Image.Image, max_side: int = 1400) -> bytes:
    im = img.copy()
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "PNG", optimize=True)
    return buf.getvalue()


def is_camera_photo(data: bytes) -> bool:
    """Foto da fotocamera/telefono (EXIF con marca o modello): per le soglie tarate sulle foto."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            ex = im.getexif()
            return bool(ex.get(271) or ex.get(272))
    except Exception:  # noqa: BLE001  (PDF o formato non immagine)
        return False

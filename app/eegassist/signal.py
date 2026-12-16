"""Ingresso segnale (EDF/BDF): caricamento, montaggio LB-18, finestre, rendering e rilevatore IED sul segnale."""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field

import numpy as np

from .images import SIZE, InputError

from . import config as _config  # noqa: F401  (aggiunge eeg/ a sys.path per i moduli di training)

SIG_EXT = {".edf", ".bdf", ".edf+", ".fif", ".set", ".vhdr"}


@dataclass
class Recording:
    x19: np.ndarray      # [19, T] µV, ordine analyze_eeg.CH19
    fs: float
    info: dict = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return self.x19.shape[1] / self.fs


def is_signal(filename: str) -> bool:
    return any(filename.lower().endswith(e) for e in SIG_EXT)


_PREFIXES = ("EEG:", "EEG ", "EEG-", "POL ", "E ", "EEG")
_SUFFIXES = ("-REF", "-LE", "-AVG", "-AV", "-A1", "-A2", "-M1", "-M2", "_REF", "-CZ", " REF")


def canon(name: str) -> str:
    """Nome canale -> nome 10-20 standard (gestisce prefissi/suffissi dei vari produttori e la nomenclatura 10-10)."""
    import analyze_eeg as A
    n = name.upper().strip()
    for p in _PREFIXES:
        if n.startswith(p) and len(n) > len(p):
            n = n[len(p):].strip()
            break
    for s in _SUFFIXES:
        if n.endswith(s):
            n = n[: -len(s)]
    n = n.strip(" -_.")
    n = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}.get(n, n)
    for c in A.CH19:
        if c.upper() == n:
            return c
    return n


def load(data: bytes, filename: str) -> Recording:
    import mne
    import analyze_eeg as A
    suffix = os.path.splitext(filename)[1] or ".edf"
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        try:
            r = mne.io.read_raw(path, preload=True, verbose="ERROR")
        except Exception:
            raise InputError("unreadable", "Il file di segnale non è leggibile o è danneggiato.", "The signal file is unreadable or damaged.")
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    names = [canon(c) for c in r.ch_names]
    missing = [c for c in A.CH19 if c not in names]
    if missing:
        raise InputError("channels", f"Al file mancano canali 10-20 necessari: {', '.join(missing)}.",
                         f"The file lacks required 10-20 channels: {', '.join(missing)}.")
    fs = float(r.info["sfreq"])
    x = (r.get_data(picks=[names.index(c) for c in A.CH19]) * 1e6).astype(np.float32)
    info = {"file": filename, "sfreq": fs, "duration_s": float(x.shape[1] / fs), "n_channels_file": len(r.ch_names)}
    if x.shape[1] / fs < 4:
        raise InputError("short", "La registrazione è più corta di 4 secondi.", "The recording is shorter than 4 seconds.")
    return Recording(x19=x, fs=fs, info=info)


def windows(rec: Recording, win_s: float) -> list[tuple[float, float, np.ndarray]]:
    n = int(win_s * rec.fs)
    k = rec.x19.shape[1] // n
    return [(i * win_s, (i + 1) * win_s, rec.x19[:, i * n:(i + 1) * n]) for i in range(k)]


def _bip(seg19: np.ndarray, fs: float) -> np.ndarray:
    from train_vlm_multi import bip
    return bip(seg19, fs)


def rec_scale(rec: Recording) -> float:
    """Scala tipica della registrazione (stessa regola di Source.scale in addestramento)."""
    segs = windows(rec, 4.0)
    if len(segs) > 200:
        segs = [segs[i] for i in np.linspace(0, len(segs) - 1, 200).astype(int)]
    vals = [np.percentile(np.abs(_bip(s, rec.fs)), 99) / 0.45 for _, _, s in segs]
    return float(np.median(vals)) if vals else 100.0


def render(seg19: np.ndarray, fs: float, scale: float):
    import render as R
    b = _bip(seg19, fs)
    s = float(np.clip(np.percentile(np.abs(b), 99) / 0.45, scale / 2, scale * 2))  # = Source.window_scale
    return R.render_waveform(b, fs, s, size=SIZE)


def lb18(seg19: np.ndarray, fs: float, out_fs: float = 100.0) -> np.ndarray:
    """Montaggio LB-18 filtrato e sotto-campionato per il visualizzatore."""
    import analyze_eeg as A
    b = _bip(seg19, fs)
    return A.resample(b, fs, out_fs) if fs != out_fs else b


# ------------------------------------------------------------- rilevatore sul segnale (EEG-DINO v3a)
def signal_available() -> bool:
    import analyze_eeg as A
    return any(A.IED_RUN.glob("model_fold*.pt"))


def ied_signal_probs(rec: Recording, starts_s: list[float], device=None, cancel=None) -> np.ndarray:
    """Probabilità IED dal rilevatore sul segnale per finestre di 4 s che iniziano a starts_s (media dei 9 fold)."""
    import json
    import torch
    import analyze_eeg as A
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x200 = A.resample(rec.x19, rec.fs, 200)
    cfg = json.loads((A.IED_RUN / "config.json").read_text()) if (A.IED_RUN / "config.json").exists() else {"n_times": 800}
    nt = int(cfg["n_times"])
    pad = (nt - 800) // 2
    xp = np.pad(x200, ((0, 0), (pad, pad)), mode="reflect") if pad else x200
    W = np.stack([xp[:, int(s * 200):int(s * 200) + nt] for s in starts_s])
    Xz = np.stack([A.zprep(w[None], 200)[0] for w in W])
    model = A.ied_net(cfg).to(dev).eval()
    probs = []
    for f in sorted(A.IED_RUN.glob("model_fold*.pt")):
        if cancel and cancel():
            from .engine import Cancelled
            raise Cancelled()
        model.load_state_dict(torch.load(f, map_location=dev, weights_only=True))
        probs.append(A._run(model, Xz, dev))
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return np.mean(probs, axis=0).astype(np.float32)

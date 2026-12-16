"""Nucleo di ALMA-EEG sul segnale: canali 10-20, ricampionamento, preprocessamento e rilevatore di punte (IED).

Usato dall'app (eegassist). Rilevatore IED: rete nostra addestrata da zero (train_signal.make_net, nessun peso di terzi),
45 modelli (5 semi x 9 fold) in signal/ied, risolti da alma_hub (cartella dell'Hub, sviluppo locale o cache Hugging Face).
Le vecchie pipeline da riga di comando (SPaRCNet, EEG-DINO) sono in analyze_legacy.py (solo sviluppo, non distribuito).
"""
from __future__ import annotations

from pathlib import Path

import mne
import numpy as np
import torch
from scipy.signal import butter, resample_poly, sosfiltfilt

import alma_hub

_DEV_RUN = Path(r"D:/EEG-work/runs/sig_own_e40_app")  # percorso di sviluppo locale (assente sugli altri PC)
IED_RUN = alma_hub.resolve("signal/ied", _DEV_RUN) or _DEV_RUN
CH19 = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"]
ALIAS = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6", "FP1": "Fp1", "FP2": "Fp2", "FZ": "Fz", "CZ": "Cz", "PZ": "Pz"}
FLIP = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 16, 17, 18]
LEFT = [CH19.index(c) for c in ["Fp1", "F3", "C3", "P3", "O1", "F7", "T3", "T5"]]
RIGHT = [CH19.index(c) for c in ["Fp2", "F4", "C4", "P4", "O2", "F8", "T4", "T6"]]


# ------------------------------------------------------------------ input
def canon(name: str) -> str:
    n = name.upper().replace("EEG", "").strip()
    for suf in ("-REF", "-LE", "-AVG", "-A1", "-A2", "-M1", "-M2", "_REF"):
        n = n.replace(suf, "")
    n = n.strip(" -_")
    if n in ALIAS:
        return ALIAS[n]
    for c in CH19:
        if c.upper() == n:
            return c
    return n


def load_eeg(path: str) -> tuple[np.ndarray, float, dict]:
    p = Path(path)
    r = mne.io.read_raw(p, preload=True, verbose="ERROR")
    names = [canon(c) for c in r.ch_names]
    missing = [c for c in CH19 if c not in names]
    if missing:
        raise ValueError(f"Mancano canali 10-20 necessari: {missing}. Canali presenti: {r.ch_names}")
    x = r.get_data()[[names.index(c) for c in CH19]] * 1e6
    info = {"file": p.name, "sfreq": float(r.info["sfreq"]), "duration_s": float(x.shape[1] / r.info["sfreq"]),
            "n_channels_file": len(r.ch_names)}
    return x.astype(np.float32), float(r.info["sfreq"]), info


def resample(x, fs, target):
    if fs == target:
        return x
    from math import gcd
    a, b = int(round(target)), int(round(fs))
    g = gcd(a, b)
    return resample_poly(x, a // g, b // g, axis=-1).astype(np.float32)


def zprep(w: np.ndarray, fs: float) -> np.ndarray:
    sos = butter(4, [1.0, 45.0], btype="bandpass", fs=fs, output="sos")
    w = sosfiltfilt(sos, w, axis=-1).astype(np.float32)
    w -= w.mean(axis=1, keepdims=True)
    m, s = w.mean(axis=(1, 2), keepdims=True), w.std(axis=(1, 2), keepdims=True)
    return np.clip((w - m) / np.maximum(s, 1e-7), -8, 8).astype(np.float32)


def windows(x, win, step):
    n = (x.shape[1] - win) // step + 1
    starts = np.arange(max(n, 0)) * step
    return np.stack([x[:, s:s + win] for s in starts]) if n > 0 else np.zeros((0, x.shape[0], win), np.float32), starts


# ------------------------------------------------------------------ rilevatore IED
def ied_net(cfg: dict):
    """Rete del rilevatore IED descritta da config.json (solo l'architettura nostra 'net')."""
    if cfg.get("arch") != "net":
        raise ValueError(f"architettura IED non supportata: {cfg.get('arch')!r} (attesa 'net')")
    from train_signal import make_net
    return make_net()


@torch.no_grad()
def _run(model, X, dev, bs=32):
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs]).to(dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            p = (model(xb).float().softmax(1)[:, 1] + model(xb[:, FLIP]).float().softmax(1)[:, 1]) / 2
        out.append(p.cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)

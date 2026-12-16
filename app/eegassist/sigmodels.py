"""Modelli dedicati sul segnale (pacchetto runs/app_sig di build_app_sigmodels.py).

- abn : normale/patologico PER REGISTRAZIONE = media 50/50 di misure cliniche (gradient boosting, senza età) e CNN (3 semi)
        su 30 finestre consecutive da 10 s (da 60 s, come NMT).
- iiic: pattern di terapia intensiva, CNN + spettrogramma (3+3 semi) su finestre da 50 s (come HMS).
- sz  : crisi, CNN sz2 (3 semi) su finestre da 10 s; l'app la fonde 50/50 con il modello immagini.
Ingresso: Recording (19 canali µV, ordine analyze_eeg.CH19). Tutto gira anche su CPU."""
from __future__ import annotations

import json
import os
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import config as _config  # noqa: F401  (eeg/ nel sys.path)

_LEGACY = "D:/EEG-work/runs/app_sig"
if os.environ.get("EEGA_SIGMODELS"):
    BUNDLE = Path(os.environ["EEGA_SIGMODELS"])
else:
    import alma_hub
    BUNDLE = alma_hub.resolve("signal/app_sig", _LEGACY) or Path(_LEGACY)
FILES = {"abn": ["abn_feat_noage.pkl"] + [f"abn_cnn_s{s}.pt" for s in range(3)],
         "iiic": [f"iiic_cnn_s{s}.pt" for s in range(3)] + [f"iiic_spec_s{s}.pt" for s in range(3)],
         "sz": [f"sz_cnn_s{s}.pt" for s in range(3)],
         "loc": ["loc_feat.pkl"]}
# Impronte dei file .pkl rilasciati: pickle puo' eseguire codice, quindi si carica solo un file identico a quello pubblicato.
PICKLE_SHA256 = {"abn_feat_noage.pkl": "5eef4cc49404fbb19f0ce0e92c8b8c67411d38acafe62a7a3557cdae0ce30edd",
                 "loc_feat.pkl": "99fe0dc681bad91ee194d9210b93bd042c03563ed3b09ea3c1961d7e5e0b8062"}
MAX_IIIC = 60   # finestre da 50 s al massimo (registrazioni lunghe: campionamento uniforme)


def _safe_pickle(name: str):
    """Carica un .pkl del bundle solo se la sua sha256 coincide con quella fissata in PICKLE_SHA256."""
    import hashlib
    if name not in PICKLE_SHA256:
        raise ValueError(f"file pickle non previsto: {name}")
    data = (Path(BUNDLE) / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != PICKLE_SHA256[name]:
        raise ValueError(f"sha256 di {name} non corrisponde al file pubblicato: caricamento rifiutato")
    return pickle.loads(data)  # noqa: S301  (contenuto verificato sopra)


def available(task: str, bundle: Path | None = None) -> bool:
    b = Path(bundle or BUNDLE)
    return (b / "meta.json").exists() and all((b / f).exists() for f in FILES[task])


@lru_cache(maxsize=1)
def meta() -> dict:
    return json.loads((BUNDLE / "meta.json").read_text(encoding="utf-8"))


def _dev():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=3)
def _nets(task: str):
    import torch
    from train_sig_cls import Net, SpecNet
    dev = _dev()
    out = []
    for f in FILES[task]:
        if not f.endswith(".pt"):
            continue
        nc = 6 if task == "iiic" else 2
        n = SpecNet(nc, pretrained=False) if "_spec_" in f else Net(nc)  # terapia intensiva: rete + spettrogramma
        n.load_state_dict(torch.load(BUNDLE / f, map_location="cpu", weights_only=True))
        out.append(n.to(dev).eval())
    return out


def _probs(task: str, X: np.ndarray, cancel=None, bs: int = 32) -> np.ndarray:
    """X [N,18,T] preparato -> media dei semi delle softmax [N,ncls]."""
    import torch
    dev = _dev()
    acc = []
    with torch.no_grad():
        for net in _nets(task):
            ps = []
            for i in range(0, len(X), bs):
                if cancel and cancel():
                    from .engine import Cancelled
                    raise Cancelled()
                x = torch.from_numpy(np.ascontiguousarray(X[i:i + bs], np.float32)).to(dev)
                ps.append(torch.softmax(net(x).float(), 1).cpu().numpy())
            acc.append(np.concatenate(ps))
    return np.mean(acc, 0)


def _x200(rec) -> np.ndarray:
    import analyze_eeg as A
    return A.resample(rec.x19, rec.fs, 200).astype(np.float32)


def _cut(x200: np.ndarray, starts_s, n: int) -> np.ndarray:
    """Finestre [N,19,n] a 200 Hz; quella oltre la fine viene completata con zeri (come HMS)."""
    out = []
    for s in starts_s:
        w = x200[:, int(round(s * 200)):int(round(s * 200)) + n]
        if w.shape[1] < n:
            w = np.pad(w, ((0, 0), (0, n - w.shape[1])))
        out.append(w)
    return np.stack(out) if out else np.zeros((0, 19, n), np.float32)


# ------------------------------------------------------------------ normale / patologico (registrazione)
def abn_starts(duration_s: float, n: int = 30, win: float = 10.0, start: float = 60.0) -> list[float]:
    """30 finestre consecutive da 10 s a partire da 60 s (NMT); se la registrazione è corta si parte prima."""
    k = int(duration_s // win)
    if k <= 0:
        return []
    m = min(n, k)
    s0 = min(start, (k - m) * win)
    return [s0 + i * win for i in range(m)]


def abn_features_rec(W: np.ndarray) -> "pd.DataFrame":
    """W [N,19,2000] µV @200 Hz -> una riga di misure aggregate (stesse colonne di abn_features.py, senza età)."""
    import pandas as pd
    import abn_features as AF
    F = AF.window_features(W)
    wf = pd.DataFrame(F, columns=AF.window_features.names)
    wf["rec"] = "x"
    g = wf.groupby("rec")
    agg = pd.concat({"mean": g.mean(), "med": g.median(), "p10": g.quantile(0.1), "p90": g.quantile(0.9), "std": g.std()}, axis=1)
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.insert(0, "nwin", len(W))
    return agg


def abn_record(rec, cancel=None) -> dict:
    from train_sig_cls import prep
    starts = abn_starts(rec.duration_s)
    if not starts:
        return {"skipped": "short"}
    W = _cut(_x200(rec), starts, 2000)
    clf = _safe_pickle("abn_feat_noage.pkl")
    feat = abn_features_rec(W)
    p_feat = float(clf["model"].predict_proba(feat[clf["cols"]])[:, 1][0])
    pw = _probs("abn", np.stack([prep(w, "abn") for w in W]), cancel)[:, 1]
    p_cnn = float(pw.mean())
    wts = meta()["abn"]["weights"]
    p = wts["feat"] * p_feat + wts["cnn"] * p_cnn
    return {"p": round(p, 4), "p_feat": round(p_feat, 4), "p_cnn": round(p_cnn, 4), "n_windows": len(starts),
            "start_s": starts[0], "end_s": starts[-1] + 10.0}


# ------------------------------------------------------------------ terapia intensiva (50 s)
def iiic_starts(duration_s: float, win: float = 50.0) -> list[float]:
    k = max(int(duration_s // win), 1)  # almeno una finestra (completata con zeri se più corta)
    idx = np.unique(np.linspace(0, k - 1, min(MAX_IIIC, k)).astype(int))
    return [float(i * win) for i in idx]


def iiic_windows(rec, cancel=None) -> list[tuple[float, float, list[float]]]:
    from train_sig_cls import prep
    starts = iiic_starts(rec.duration_s)
    W = _cut(_x200(rec), starts, 10000)
    P = _probs("iiic", np.stack([prep(w, "iiic") for w in W]), cancel)
    return [(s, min(s + 50.0, rec.duration_s), [float(v) for v in p]) for s, p in zip(starts, P)]


# ------------------------------------------------------------------ crisi (10 s)
def sz_prep(w19: np.ndarray) -> np.ndarray:
    """[19,2000] µV @200 Hz -> LB18 come prep_sz2.pre (0.5-45 Hz, 100 Hz, /50 µV)."""
    import render as R
    from prep_sz2 import pre
    b = w19[R._A].astype(np.float32) - w19[R._B].astype(np.float32)
    return pre(b).astype(np.float32)


def sz_probs(rec, starts_s, cancel=None) -> np.ndarray:
    if not len(starts_s):
        return np.zeros(0, np.float32)
    W = _cut(_x200(rec), starts_s, 2000)
    return _probs("sz", np.stack([sz_prep(w) for w in W]), cancel)[:, 1].astype(np.float32)


# ------------------------------------------------------------------ sede delle punte (4 s, misure topografiche)
@lru_cache(maxsize=1)
def _loc_model():
    return _safe_pickle("loc_feat.pkl")


def loc_probs(rec, starts_s) -> np.ndarray:
    """Finestre da 4 s (punte candidate) -> probabilità [N,5] (frontale, temporale, centro-parietale, occipitale, generalizzata)."""
    import analyze_eeg as A
    import loc_features as LF
    if not len(starts_s):
        return np.zeros((0, 5), np.float32)
    m = _loc_model()
    fs, n = m["fs"], m["n_times"]
    x = A.resample(rec.x19, rec.fs, fs).astype(np.float32)
    W = []
    for s in starts_s:
        w = x[:, int(round(s * fs)):int(round(s * fs)) + n]
        W.append(np.pad(w, ((0, 0), (0, n - w.shape[1]))) if w.shape[1] < n else w)
    P = np.zeros((len(W), 5))
    P[:, m["model"].classes_] = m["model"].predict_proba(LF.feats(np.stack(W)))
    return P.astype(np.float32)

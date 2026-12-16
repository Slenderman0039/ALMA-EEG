"""Ramo segnale: EEG-DINO Medium fine-tuned su vEpiSet, CV a 9 fold per soggetto.

Protocollo allineato a arXiv 2611.05538 (C.3): finestre 4 s, IED sì/no, metriche BA (soglia scelta su
validazione massimizzando BA) / AUPRC (average precision) / AUROC.

Uso: python train_signal.py --folds 0 1 2 ... --out D:/EEG-work/runs/eegdino
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.signal import butter, resample_poly, sosfiltfilt
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score

import os as _os
WORK = _os.environ.get("EEG_WORK", "D:/EEG-work")
DATA = Path(WORK) / "vepiset"
# Indici per lo scambio emisferico (CH19: Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 Fz Cz Pz)
FLIP = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 16, 17, 18]


def preprocess(x250: np.ndarray, clip: float = 8.0) -> np.ndarray:
    """[N,19,1000] µV @250 Hz -> [N,19,800] @200 Hz, banda 1-45, CAR, z-score per finestra (ricetta SenuaLab)."""
    x = x250.astype(np.float32)
    sos = butter(4, [1.0, 45.0], btype="bandpass", fs=250, output="sos")
    x = sosfiltfilt(sos, x, axis=-1).astype(np.float32)
    x -= x.mean(axis=1, keepdims=True)
    x = resample_poly(x, 4, 5, axis=-1).astype(np.float32)
    m = x.mean(axis=(1, 2), keepdims=True)
    s = x.std(axis=(1, 2), keepdims=True)
    return np.clip((x - m) / np.maximum(s, 1e-7), -clip, clip).astype(np.float32)


def ba_threshold(y: np.ndarray, p: np.ndarray) -> float:
    cands = np.unique(np.quantile(p, np.linspace(0.0, 1.0, 801)))
    best_t, best = 0.5, -1.0
    for t in cands:
        b = balanced_accuracy_score(y, (p >= t).astype(int))
        if b > best or (b == best and t > best_t):
            best, best_t = b, float(t)
    return best_t


def metrics(y, p, t):
    return {"BA": float(balanced_accuracy_score(y, (p >= t).astype(int))),
            "AUPRC": float(average_precision_score(y, p)),
            "AUROC": float(roc_auc_score(y, p)), "thr": float(t)}


def make_model(n_times: int = 800):
    from eeg_ied_detector.eegdino_model import load_official_eegdino_encoder, make_eegdino_medium_model
    m = make_eegdino_medium_model(n_times=n_times)
    load_official_eegdino_encoder(m)
    return m


def make_net():
    """Rete nostra da zero (nessun peso pre-addestrato di terzi): CNN residua + GRU bidirezionale + attenzione (train_sig_cls.Net), 19 canali."""
    import torch.nn as nn
    from train_sig_cls import Net
    n = Net(2)
    n.stem[0] = nn.Conv1d(19, 64, 7, 2, 3, bias=False)
    return n


@torch.no_grad()
def predict(model, X, dev, bs=64, tta=True):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs]).to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            p = model(xb).float().softmax(1)[:, 1]
            if tta:
                p = (p + model(xb[:, FLIP]).float().softmax(1)[:, 1]) / 2
        out.append(p.cpu().numpy())
    return np.concatenate(out)


def run_fold(k, fold, X, y, meta, args, dev, NEG=None, EXT=None):
    tr = meta.subject.isin(fold["train"]).values
    va = meta.subject.isin(fold["val"]).values
    te = meta.subject.isin(fold["test"]).values
    Xtr, ytr = X[tr], y[tr]
    n_v = len(ytr)
    if EXT is not None:  # dati esterni SOLO in addestramento (NMT-Events, registrazioni 'train'): test/val restano vEpiSet
        Xtr = np.concatenate([Xtr, EXT[0]]); ytr = np.concatenate([ytr, EXT[1]])
    if args.arch == "net":  # da zero: stesso lr per tutto
        model = make_net().to(dev)
        opt = torch.optim.AdamW([{"params": list(model.parameters()), "lr": args.lr_head}], weight_decay=args.wd)
    else:
        model = make_model(X.shape[-1]).to(dev)
        enc = [p for n, p in model.named_parameters() if not n.startswith("final_layer")]
        head = [p for n, p in model.named_parameters() if n.startswith("final_layer")]
        opt = torch.optim.AdamW([{"params": enc, "lr": args.lr_enc}, {"params": head, "lr": args.lr_head}],
                                weight_decay=args.wd)
    steps = args.epochs * (args.samples_per_epoch // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=steps,
                                                pct_start=0.1, anneal_strategy="cos")
    scaler = torch.amp.GradScaler("cuda")
    pos, neg = np.flatnonzero(ytr[:n_v] == 1), np.flatnonzero(ytr[:n_v] == 0)
    epos, eneg = np.flatnonzero(ytr[n_v:] == 1) + n_v, np.flatnonzero(ytr[n_v:] == 0) + n_v
    rng = np.random.default_rng(args.seed + k)
    pw = None
    if args.pos_balance > 0:  # peso per sede della punta (solo punte vEpiSet di addestramento)
        st = meta.subtype.values[tr][pos]
        cnt = pd.Series(st).value_counts()
        pw = np.array([cnt[v] for v in st], np.float64) ** -args.pos_balance
        pw /= pw.sum()
        print(f"  fold {k} sedi train:", cnt.to_dict(), flush=True)
    epw = None
    if args.cp_boost != 1.0 and EXT is not None and len(EXT) > 2:  # punte esterne centro-parietali sovra-campionate
        reg = EXT[2][epos - n_v]
        epw = np.where(reg == "cp", args.cp_boost, 1.0); epw /= epw.sum()
        print(f"  fold {k} NMT-Events cp tra i positivi: {(reg == 'cp').mean():.3f} -> {epw[reg == 'cp'].sum():.3f}", flush=True)
    best, best_state, bad = -1.0, None, 0
    for ep in range(args.epochs):
        model.train()
        n = args.samples_per_epoch
        ne = int(n * args.extra_frac) if len(epos) else 0
        nv = n - ne
        idx = np.concatenate([rng.choice(pos, int(nv * args.pos_frac), p=pw), rng.choice(neg, nv - int(nv * args.pos_frac))]
                             + ([rng.choice(epos, int(ne * args.pos_frac), p=epw), rng.choice(eneg, ne - int(ne * args.pos_frac))] if ne else []))
        rng.shuffle(idx)
        t0, tot = time.time(), 0.0
        for i in range(0, n - args.bs + 1, args.bs):
            b = idx[i:i + args.bs]
            xb = Xtr[b].copy()
            yb = ytr[b].copy()
            if NEG is not None:  # negativi duri: finestre 4 s da EEG normali NMT (artefatti, transitori fisiologici)
                rep = np.flatnonzero(rng.random(len(b)) < args.nmt_neg_frac)
                for j in rep:
                    w = NEG[rng.integers(len(NEG))]
                    o = rng.integers(0, w.shape[-1] - xb.shape[-1] + 1)
                    c = w[:, o:o + xb.shape[-1]].astype(np.float32)
                    xb[j] = np.clip((c - c.mean()) / max(c.std(), 1e-6), -8, 8)
                    yb[j] = 0
            # augment: scambio emisferico, scala ampiezza, shift circolare, dropout canale
            flip = rng.random(len(b)) < 0.5
            xb[flip] = xb[flip][:, FLIP]
            xb *= rng.uniform(0.8, 1.2, (len(b), 1, 1)).astype(np.float32)
            sh = rng.integers(-80, 81, len(b))
            xb = np.stack([np.roll(xb[j], sh[j], axis=-1) for j in range(len(b))])
            drop = rng.random((len(b), 19)) < 0.05
            xb[drop] = 0
            xt = torch.from_numpy(xb).to(dev)
            yt = torch.from_numpy(yb).long().to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(model(xt).float(), yt, label_smoothing=0.02)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        pv = predict(model, X[va], dev)
        ap = average_precision_score(y[va], pv)
        print(f"  fold {k} ep {ep} loss {tot / (n // args.bs):.4f} val AUPRC {ap:.4f} AUROC {roc_auc_score(y[va], pv):.4f} ({time.time() - t0:.0f}s)", flush=True)
        if ap > best:
            best, bad = ap, 0
            best_state = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    pv, pt = predict(model, X[va], dev), predict(model, X[te], dev)
    t = ba_threshold(y[va], pv)
    res = {"fold": k, "val": metrics(y[va], pv, t), "test": metrics(y[te], pt, t)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"idx": meta.idx[te].values, "subject": meta.subject[te].values, "y": y[te], "p": pt, "thr": t}).to_csv(out / f"test_fold{k}.csv", index=False)
    pd.DataFrame({"idx": meta.idx[va].values, "y": y[va], "p": pv}).to_csv(out / f"val_fold{k}.csv", index=False)
    if args.save_model:
        torch.save(best_state, out / f"model_fold{k}.pt")
    (out / f"result_fold{k}.json").write_text(json.dumps(res, indent=1))
    print(f"FOLD {k} TEST", res["test"], flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(9)))
    ap.add_argument("--out", default=r"D:/EEG-work/runs/eegdino")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--samples-per-epoch", type=int, default=6000)
    ap.add_argument("--pos-frac", type=float, default=0.35)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr-enc", type=float, default=3e-5)
    ap.add_argument("--lr-head", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=2611)
    ap.add_argument("--save-model", action="store_true")
    ap.add_argument("--ctx", action="store_true", help="input 12 s con contesto (X_ctx200.npy)")
    ap.add_argument("--neg-min-age", type=float, default=0.0, help="usa solo negativi NMT con eta >= questo valore")
    ap.add_argument("--extra-frac", type=float, default=0.0, help="quota di esempi da NMT-Events (split train, con contesto)")
    ap.add_argument("--arch", default="eegdino", choices=["eegdino", "net"], help="net = rete nostra da zero (pesi ridistribuibili)")
    ap.add_argument("--pos-balance", type=float, default=0.0,
                    help="punte vEpiSet campionate con peso count(sede)^-a (1 = sedi bilanciate; aiuta le sedi rare, es. centro-parietale)")
    ap.add_argument("--cp-boost", type=float, default=1.0,
                    help="NMT-Events: peso delle punte centro-parietali (nmte/region.csv) tra i positivi esterni")
    ap.add_argument("--nmt-neg-frac", type=float, default=0.0, help="quota del batch sostituita da finestre di EEG normali NMT")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = torch.device("cuda")
    meta = pd.read_csv(DATA / "meta.csv")
    folds = json.loads((DATA / "folds.json").read_text())
    cache = DATA / ("X_ctx200.npy" if args.ctx else "X_pre200.npy")
    if not cache.exists() and not args.ctx:
        Xr = np.load(DATA / "X.npy", mmap_mode="r")
        np.save(cache, np.concatenate([preprocess(np.asarray(Xr[i:i + 2048])) for i in range(0, len(Xr), 2048)]))
    X = np.load(cache).astype(np.float32)
    y = meta.label.values.astype(np.int64)
    print("X", X.shape, "pos", y.sum(), flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "config.json").write_text(json.dumps({"n_times": int(X.shape[-1]), "ctx": bool(args.ctx), "nmt_neg_frac": args.nmt_neg_frac, "neg_min_age": args.neg_min_age, "extra_frac": args.extra_frac, "pos_balance": args.pos_balance, "cp_boost": args.cp_boost, "arch": args.arch}))
    NEG = None
    if args.nmt_neg_frac > 0:
        if args.ctx:
            NEG = np.load(WORK + r"/nmt/X_negctx.npy")
            if args.neg_min_age > 0:
                NEG = NEG[np.load(WORK + r"/nmt/X_negctx_age.npy") >= args.neg_min_age]
        else:
            win = pd.read_csv(WORK + r"/nmt/win.csv")
            sel = np.flatnonzero(((win.label == 0) & (win.split == "train")).values)
            NEG = np.asarray(np.load(WORK + r"/nmt/X_pre.npy", mmap_mode="r")[sel])
        print("NMT negativi", NEG.shape, flush=True)
    EXT = None
    if args.extra_frac > 0:
        nm = pd.read_csv(WORK + r"/nmte/meta.csv"); sel = (nm.split == "train").values
        EXT = (np.load(WORK + r"/nmte/X_ctx200.npy", mmap_mode="r")[sel].astype(np.float32), nm.label.values[sel].astype(np.int64))
        if Path(WORK + r"/nmte/region.csv").exists():  # sede delle punte esterne (nmte_regions.py)
            rg = pd.read_csv(WORK + r"/nmte/region.csv").set_index("idx").region.fillna("")
            EXT = EXT + (rg.loc[nm.idx.values[sel]].values.astype(str),)
        print("NMT-Events extra", EXT[0].shape, "pos", int(EXT[1].sum()), flush=True)
    for k in args.folds:
        run_fold(k, folds[k], X, y, meta, args, dev, NEG, EXT)


if __name__ == "__main__":
    main()

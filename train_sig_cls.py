"""Modelli dedicati sul segnale per i compiti 'abn' (normale/patologico, NMT) e 'iiic' (pattern terapia intensiva, HMS).

Rete: montaggio doppia banana (LB18) -> CNN 1D residua -> GRU bidirezionale -> pooling con attenzione.
iiic: 50 s @100 Hz, target = voti degli esperti (soft), perdita KL; 2 fasi (tutti, poi solo n_votes>=10) come i
vincitori della gara Kaggle HMS. abn: 10 s @100 Hz, giudizio per REGISTRAZIONE = media delle finestre.
Valutazione: iiic su test per paziente (stessi pazienti della VLM): KL, BA per eeg_id (tutti e con >=10 voti);
abn su split ufficiale NMT 'eval': AUROC/BA per finestra e per registrazione.
Uso: python train_sig_cls.py --task iiic|abn [--seed 0] [--device cuda] [--limit N per prova veloce]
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
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, resample_poly, sosfiltfilt
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import render as R

W = Path(__import__("os").environ.get("EEG_WORK", "D:/EEG-work"))
FLIP = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 16, 17, 18]
_P = list(zip(list(R._A), list(R._B)))
BFLIP = [_P.index((FLIP[a], FLIP[b])) for a, b in _P]  # scambio emisferico nel montaggio LB18
CLASSES = ["Seizure", "LPD", "GPD", "LRDA", "GRDA", "Other"]
SOS = {"iiic": butter(4, [0.5, 40.0], btype="bandpass", fs=200, output="sos"),
       "abn": butter(4, [0.5, 45.0], btype="bandpass", fs=200, output="sos")}


def prep(x19: np.ndarray, task: str) -> np.ndarray:
    """[19,T] µV @200 Hz -> [18,T/2] LB18 @100 Hz normalizzato."""
    b = x19[R._A].astype(np.float32) - x19[R._B].astype(np.float32)
    b -= np.median(b, axis=-1, keepdims=True)
    b = sosfiltfilt(SOS[task], b, axis=-1, padtype="even", padlen=400)
    b = resample_poly(b, 1, 2, axis=-1)
    if task == "iiic":  # ampiezza assoluta informativa (µV veri)
        b = np.clip(b / 50.0, -20, 20)
    else:  # NMT ha un fattore di scala anomalo: normalizzazione robusta per finestra
        b = np.clip(b / (np.median(np.abs(b)) * 1.4826 + 1e-6) / 4.0, -20, 20)
    return b.astype(np.float32)


class DS(torch.utils.data.Dataset):
    def __init__(self, path, idx, targets, task, train, pre=False):
        self.path, self.idx, self.t, self.task, self.train = str(path), np.asarray(idx), np.asarray(targets, np.float32), task, train
        self.pre, self.X = pre, None

    def __len__(self):
        return len(self.idx)

    def __getstate__(self):
        d = dict(self.__dict__)
        d["X"] = None
        return d

    def __getitem__(self, i):
        if self.X is None:
            self.X = np.load(self.path, mmap_mode="r")
        x = np.asarray(self.X[self.idx[i]], np.float32)
        if self.pre:  # gia' LB18 @100 Hz normalizzato: aumentazioni leggere (CPU minima, per GPU cloud con pochi core)
            if self.train:
                rng = np.random.default_rng()
                if rng.random() < 0.5:
                    x = x[BFLIP]
                x = x * rng.uniform(0.8, 1.25)
                if rng.random() < 0.5:
                    x = np.roll(x, int(rng.integers(-200, 200)), axis=-1)
                x = x + rng.normal(0, 0.02, x.shape).astype(np.float32)
            return torch.from_numpy(np.ascontiguousarray(x, np.float32)), torch.from_numpy(self.t[i])
        if self.train:
            rng = np.random.default_rng()
            if rng.random() < 0.5:
                x = x[FLIP]
            x = x * rng.uniform(0.8, 1.25)
            if rng.random() < 0.5:  # spostamento circolare breve
                x = np.roll(x, int(rng.integers(-400, 400)), axis=-1)
        b = prep(x, self.task)
        if self.train:
            b = b + np.random.default_rng().normal(0, 0.02, b.shape).astype(np.float32)
        return torch.from_numpy(b), torch.from_numpy(self.t[i])


class Res(nn.Module):
    def __init__(self, a, b, s):
        super().__init__()
        self.c1, self.n1 = nn.Conv1d(a, b, 7, s, 3, bias=False), nn.BatchNorm1d(b)
        self.c2, self.n2 = nn.Conv1d(b, b, 7, 1, 3, bias=False), nn.BatchNorm1d(b)
        self.sk = nn.Sequential(nn.Conv1d(a, b, 1, s, bias=False), nn.BatchNorm1d(b)) if (a != b or s != 1) else nn.Identity()

    def forward(self, x):
        return F.gelu(self.n2(self.c2(F.gelu(self.n1(self.c1(x))))) + self.sk(x))


class Net(nn.Module):
    def __init__(self, ncls, w=64):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(18, w, 7, 2, 3, bias=False), nn.BatchNorm1d(w), nn.GELU())
        self.body = nn.Sequential(Res(w, w, 2), Res(w, 2 * w, 2), Res(2 * w, 2 * w, 2), Res(2 * w, 4 * w, 2), Res(4 * w, 4 * w, 2))
        self.gru = nn.GRU(4 * w, 128, batch_first=True, bidirectional=True)
        self.att = nn.Linear(256, 1)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, ncls))

    def forward(self, x):
        h, _ = self.gru(self.body(self.stem(x)).transpose(1, 2))
        a = torch.softmax(self.att(h), 1)
        return self.head((a * h).sum(1))


class MemLoader:
    """Dati preparati interamente in RAM (il disco D: e' meccanico: letture casuali lente); aumentazioni sulla GPU."""

    def __init__(self, X, idx, t, bs, train, dev, weights=None):
        self.X, self.idx, self.bs, self.train, self.dev = X, np.asarray(idx), bs, train, dev
        self.t = torch.tensor(np.asarray(t, np.float32))
        self.w = None if weights is None else np.asarray(weights, np.float64) / np.sum(weights)

    def __len__(self):
        return len(self.idx) // self.bs if self.train else math.ceil(len(self.idx) / self.bs)

    def __iter__(self):
        n = len(self.idx)
        if self.train:
            order = np.random.choice(n, n, replace=True, p=self.w) if self.w is not None else np.random.permutation(n)
        else:
            order = np.arange(n)
        for b in range(len(self)):
            sel = order[b * self.bs:(b + 1) * self.bs]
            x = torch.from_numpy(np.asarray(self.X[self.idx[sel]])).to(self.dev, non_blocking=True).float()
            t = self.t[sel].to(self.dev)
            if self.train:
                B = x.shape[0]
                f = torch.rand(B, device=x.device) < 0.5
                x = torch.where(f[:, None, None], x[:, BFLIP], x)
                x = x * torch.empty(B, 1, 1, device=x.device).uniform_(0.8, 1.25)
                if np.random.rand() < 0.5:
                    x = torch.roll(x, int(np.random.randint(-200, 200)), dims=-1)
                x = x + 0.02 * torch.randn_like(x)
            yield x, t


class SpecNet(nn.Module):
    """Ramo spettrogramma (ricetta dei vincitori HMS): STFT delle 4 catene della doppia banana (0.4-20 Hz), affiancate
    2x2 in un'immagine, EfficientNet-B0 pre-addestrata su ImageNet."""

    def __init__(self, ncls, pretrained=True):
        super().__init__()
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
        self.bb = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)  # app: pesi dal file
        self.bb.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, ncls))
        self.register_buffer("win", torch.hann_window(256), persistent=False)

    def spec(self, x):
        with torch.autocast(x.device.type, enabled=False):
            B, C, T = x.shape
            S = torch.stft(x.float().reshape(B * C, T), n_fft=256, hop_length=50, window=self.win, return_complex=True)
            P = (S.abs() ** 2)[:, 1:53].reshape(B, C, 52, -1)
            ch = [P[:, a:a + 4].mean(1) for a in (0, 4, 8, 12)]
            img = torch.cat([torch.cat(ch[:2], -1), torch.cat(ch[2:], -1)], -2)
            img = torch.log(img + 1e-4)
            img = (img - img.mean((1, 2), keepdim=True)) / (img.std((1, 2), keepdim=True) + 1e-6)
            img = F.interpolate(img[:, None], size=(256, 256), mode="bilinear", align_corners=False)
        return img.expand(-1, 3, -1, -1)

    def forward(self, x):
        return self.bb(self.spec(x))


def soft_ce(logits, t):
    return -(t * F.log_softmax(logits.float(), 1)).sum(1).mean()


def predict(model, loader, dev):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        for x, _ in loader:
            out.append(torch.softmax(model(x.to(dev)).float(), 1).cpu().numpy())
    return np.concatenate(out)


def kl(t, p):
    t, p = np.clip(t, 1e-7, 1), np.clip(p, 1e-7, 1)
    return float((t * np.log(t / p)).sum(1).mean())


def loaders(task, limit):
    if task == "iiic":
        m = pd.read_csv(W / "hms50/meta.csv")
        tgt = m[[f"p_{c}" for c in CLASSES]].values
        path = W / "hms50/Xpre.npy"
        sp = m.split.values
        tr, va, te = np.flatnonzero(sp == "train"), np.flatnonzero(sp == "val"), np.flatnonzero(sp == "test")
    elif task in ("sz", "sz2"):
        m = pd.read_csv(W / f"{task}/meta.csv")
        tgt = np.eye(2)[m.label.values]
        path = W / f"{task}/Xpre.npy"
        sp = m.split.values
        tr, va, te = np.flatnonzero(sp == "train"), np.flatnonzero(sp == "val"), np.flatnonzero(sp == "test")
    else:
        m = pd.read_csv(W / "nmt/win.csv")
        tgt = np.eye(2)[m.label.values]
        path = W / "nmt/Xpre.npy"
        recs = m[m.split == "train"].rec.unique()
        rng = np.random.default_rng(0)
        vrec = set(rng.choice(recs, int(0.12 * len(recs)), replace=False))
        isv = m.rec.isin(vrec).values
        tr = np.flatnonzero((m.split == "train").values & ~isv)
        va = np.flatnonzero(isv)
        te = np.flatnonzero((m.split == "eval").values)
    if limit:
        tr, va, te = tr[:limit], va[: limit // 4], te[: limit // 4]
    return m, tgt, path, tr, va, te


PRE = False


def run(a):
    global PRE
    PRE = a.pre
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device(a.device)
    m, tgt, path, tr, va, te = loaders(a.task, a.limit)
    out = Path(a.out or W / f"runs/sigcls_{a.task}{'_spec' if a.arch == 'spec' else ''}_s{a.seed}")
    out.mkdir(parents=True, exist_ok=True)
    ncls = 6 if a.task == "iiic" else 2
    model = (SpecNet(ncls) if a.arch == "spec" else Net(ncls)).to(dev)
    t0 = time.time()
    XA = np.load(path)  # tutto in RAM (float16)
    print("dati in RAM", XA.shape, f"{XA.nbytes / 2**30:.1f} GB", f"{time.time() - t0:.0f}s", flush=True)
    mk = lambda idx, train, weights=None: MemLoader(XA, idx, tgt[idx], a.bs, train, dev, weights)  # noqa: E731
    vl = mk(va, False)
    if a.task == "iiic":
        nv = m.n_votes.values
        stages = [(tr, a.epochs, a.lr), (tr[nv[tr] >= 10], max(1, a.epochs // 2), a.lr / 5)]
    else:
        stages = [(tr, a.epochs, a.lr)]
    best, best_state, log = -1e9, None, []
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    for si, (idx, ep, lr) in enumerate(stages):
        if a.task in ("abn", "sz", "sz2"):  # bilanciamento delle classi
            y = m.label.values[idx]
            wts = np.where(y == 1, 0.5 / max(1, y.sum()), 0.5 / max(1, (1 - y).sum()))
        else:
            wts = None
        tl = mk(idx, True, wts)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        total = ep * len(tl)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
        for e in range(ep):
            model.train()
            t0, ls = time.time(), []
            for x, t in tl:
                x, t = x.to(dev, non_blocking=True), t.to(dev, non_blocking=True)
                with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                    loss = soft_ce(model(x), t)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
                sch.step()
                ls.append(loss.item())
            pv = predict(model, vl, dev)
            if a.task == "iiic":
                sel = m.n_votes.values[va] >= 10
                score = -kl(tgt[va][sel], pv[sel])
                msg = f"val KL(>=10 voti) {-score:.4f} BA {balanced_accuracy_score(tgt[va][sel].argmax(1), pv[sel].argmax(1)):.3f}"
            elif a.task in ("sz", "sz2"):
                score = roc_auc_score(m.label.values[va], pv[:, 1])
                msg = f"val AUROC finestra {score:.4f}"
            else:
                vr = pd.DataFrame({"rec": m.rec.values[va], "y": m.label.values[va], "p": pv[:, 1]}).groupby("rec").mean()
                score = roc_auc_score(vr.y, vr.p) if vr.y.nunique() > 1 else 0.0
                msg = f"val AUROC registrazione {score:.4f}"
            print(f"fase {si} ep {e} loss {np.mean(ls):.4f} {msg} ({time.time() - t0:.0f}s)", flush=True)
            log.append({"stage": si, "epoch": e, "loss": float(np.mean(ls)), "val": float(score)})
            if score > best:
                best, best_state = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    torch.save(best_state, out / "model.pt")
    pt, pv = predict(model, mk(te, False), dev), predict(model, vl, dev)
    res = {"task": a.task, "seed": a.seed, "best_val": best, "log": log}
    if a.task == "iiic":
        cols = [f"q_{c}" for c in CLASSES]
        for kind, idx, p in (("test", te, pt), ("val", va, pv)):
            d = m.iloc[idx][["idx", "eeg_id", "patient_id", "n_votes"] + [f"p_{c}" for c in CLASSES]].copy()
            d[cols] = p
            d.to_csv(out / f"{kind}.csv", index=False)
        d = pd.read_csv(out / "test.csv")
        old = pd.read_csv(W / "hms/meta.csv").set_index("eeg_id")  # target per eeg_id (voti sommati), come la VLM
        e = d.groupby("eeg_id")[cols].mean().join(old[[f"p_{c}" for c in CLASSES] + ["n_votes"]])
        tt, pp = e[[f"p_{c}" for c in CLASSES]].values, e[cols].values
        hi = e.n_votes.values >= 10
        res.update(test_kl_window=kl(d[[f"p_{c}" for c in CLASSES]].values, d[cols].values),
                   test_eeg_kl=kl(tt, pp), test_eeg_ba_all=balanced_accuracy_score(tt.argmax(1), pp.argmax(1)),
                   test_eeg_ba_10votes=balanced_accuracy_score(tt[hi].argmax(1), pp[hi].argmax(1)),
                   test_eeg_kl_10votes=kl(tt[hi], pp[hi]), n_test_eeg=int(len(e)), n_test_eeg_10votes=int(hi.sum()))
    elif a.task in ("sz", "sz2"):
        for kind, idx, p in (("test", te, pt), ("val", va, pv)):
            pd.DataFrame({"idx": idx, "src": m.src.values[idx], "src_idx": m.src_idx.values[idx], "patient": m.patient.values[idx],
                          "y": m.label.values[idx], "p": p[:, 1]}).to_csv(out / f"{kind}.csv", index=False)
        ths = np.linspace(0.02, 0.98, 97)
        yv = m.label.values[va]
        thr = float(ths[np.argmax([balanced_accuracy_score(yv, pv[:, 1] >= t) for t in ths])])
        yt = m.label.values[te]
        res.update(test_auroc=roc_auc_score(yt, pt[:, 1]), test_ba=balanced_accuracy_score(yt, pt[:, 1] >= thr), thr=thr, n_test=int(len(te)),
                   **{f"test_auroc_{s_}": roc_auc_score(yt[m.src.values[te] == s_], pt[m.src.values[te] == s_, 1])
                      for s_ in ("chb", "sie") if len(set(yt[m.src.values[te] == s_])) == 2})
    else:
        for kind, idx, p in (("test", te, pt), ("val", va, pv)):
            pd.DataFrame({"idx": idx, "rec": m.rec.values[idx], "y": m.label.values[idx], "p": p[:, 1]}).to_csv(out / f"{kind}.csv", index=False)
        d = pd.read_csv(out / "test.csv")
        r = d.groupby("rec")[["y", "p"]].mean()
        v = pd.read_csv(out / "val.csv").groupby("rec")[["y", "p"]].mean()
        ths = np.linspace(0.05, 0.95, 91)
        thr = float(ths[np.argmax([balanced_accuracy_score(v.y, v.p >= t) for t in ths])])
        res.update(test_window_auroc=roc_auc_score(d.y, d.p), test_rec_auroc=roc_auc_score(r.y, r.p),
                   test_rec_ba=balanced_accuracy_score(r.y, r.p >= thr), thr_rec=thr, n_test_rec=int(len(r)))
    json.dump(res, open(out / "result.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "log"}, indent=1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["iiic", "abn", "sz", "sz2"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--arch", default="cnn", choices=["cnn", "spec"])
    ap.add_argument("--pre", action="store_true", help="iiic: usa hms50/Xpre.npy (gia' preparato)")
    run(ap.parse_args())

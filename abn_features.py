"""Normale/patologico su NMT a livello di REGISTRAZIONE con misure cliniche spiegabili.

Per ogni finestra di 10 s (nmt/X.npy, 200 Hz): potenze relative per banda (delta, theta, alpha, beta, gamma) per canale e
per regione, frequenza del ritmo di fondo posteriore (picco 6-14 Hz su O1/O2/P3/P4), rapporti lento/veloce, asimmetrie
emisferiche (log-rapporto di potenza), entropia spettrale, Hjorth, curtosi. Tutto invariante alla scala (NMT ha un
fattore di ampiezza anomalo). Aggregazione per registrazione: media, mediana, p10, p90, dev. std + età.
Modello: HistGradientBoosting. Validazione: 5 fold sulle registrazioni di train (soglia BA e predizioni OOF per la
fusione); test: split ufficiale NMT 'eval'.
Uscita: D:/EEG-work/runs/abn_feat/{feat_rec.parquet, oof_train.csv, test.csv, result.json, model.pkl}
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import kurtosis
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

W = Path("D:/EEG-work")
OUT = W / "runs/abn_feat"
FS = 200
CH = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6", "FZ", "CZ", "PZ"]
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
PAIRS = [("FP1", "FP2"), ("F3", "F4"), ("C3", "C4"), ("P3", "P4"), ("O1", "O2"), ("F7", "F8"), ("T3", "T4"), ("T5", "T6")]
REG = {"front": ["FP1", "FP2", "F3", "F4", "F7", "F8", "FZ"], "cent": ["C3", "C4", "CZ"], "temp": ["T3", "T4", "T5", "T6"],
       "post": ["P3", "P4", "PZ", "O1", "O2"]}
ix = {c: i for i, c in enumerate(CH)}


def window_features(x: np.ndarray) -> np.ndarray:
    """x [B,19,2000] -> [B,F]"""
    x = x.astype(np.float32)
    x = x - x.mean(-1, keepdims=True)
    f, p = welch(x, fs=FS, nperseg=400, axis=-1)  # 0.5 Hz
    tot = p[..., (f >= 1) & (f < 45)].sum(-1) + 1e-12
    bp = {b: p[..., (f >= lo) & (f < hi)].sum(-1) for b, (lo, hi) in BANDS.items()}
    rel = {b: v / tot for b, v in bp.items()}
    feats, names = [], []
    for b in BANDS:  # potenza relativa per canale e per regione
        feats.append(rel[b]); names += [f"rel_{b}_{c}" for c in CH]
        for r, cs in REG.items():
            feats.append(rel[b][:, [ix[c] for c in cs]].mean(1, keepdims=True)); names.append(f"rel_{b}_{r}")
    slow = (bp["delta"] + bp["theta"]) / (bp["alpha"] + bp["beta"] + 1e-12)
    feats.append(np.log(slow + 1e-6)); names += [f"slowfast_{c}" for c in CH]
    feats.append(np.log(bp["theta"] / (bp["alpha"] + 1e-12) + 1e-6)); names += [f"theta_alpha_{c}" for c in CH]
    post = [ix[c] for c in ("O1", "O2", "P3", "P4")]  # ritmo di fondo posteriore
    m = (f >= 6) & (f <= 14)
    pp = p[:, post][..., m].mean(1)
    pdr = f[m][pp.argmax(-1)]
    peak = pp.max(-1) / (pp.mean(-1) + 1e-12)
    feats += [pdr[:, None], np.log(peak[:, None])]; names += ["pdr_hz", "pdr_peakiness"]
    for a, b in PAIRS:  # asimmetrie
        for band in ("delta", "theta", "alpha", "beta"):
            feats.append(np.log((bp[band][:, ix[a]] + 1e-12) / (bp[band][:, ix[b]] + 1e-12))[:, None]); names.append(f"asym_{band}_{a}{b}")
        feats.append(np.log((tot[:, ix[a]]) / (tot[:, ix[b]]))[:, None]); names.append(f"asym_tot_{a}{b}")
    pn = p[..., (f >= 1) & (f < 45)]
    pn = pn / pn.sum(-1, keepdims=True)
    ent = -(pn * np.log(pn + 1e-12)).sum(-1)
    feats.append(ent); names += [f"sent_{c}" for c in CH]
    d1, d2 = np.diff(x, axis=-1), np.diff(x, n=2, axis=-1)
    v0, v1, v2 = x.var(-1) + 1e-12, d1.var(-1) + 1e-12, d2.var(-1) + 1e-12
    mob = np.sqrt(v1 / v0); comp = np.sqrt(v2 / v1) / mob
    feats += [mob, comp]; names += [f"hmob_{c}" for c in CH] + [f"hcomp_{c}" for c in CH]
    feats.append(np.log(kurtosis(x, axis=-1) + 3.5)); names += [f"kurt_{c}" for c in CH]
    lt = np.log(tot)  # potenza totale relativa alla mediana dei canali (invariante alla scala)
    feats.append(lt - np.median(lt, 1, keepdims=True)); names += [f"relpow_{c}" for c in CH]
    window_features.names = names
    return np.concatenate(feats, 1).astype(np.float32)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    win = pd.read_csv(W / "nmt/win.csv")
    X = np.load(W / "nmt/X.npy", mmap_mode="r")
    F = []
    for i in range(0, len(win), 2000):
        F.append(window_features(np.asarray(X[i:i + 2000])))
        print(f"finestre {min(i + 2000, len(win))}/{len(win)}", flush=True)
    F = np.concatenate(F)
    names = window_features.names
    wf = pd.DataFrame(F, columns=names)
    wf["rec"] = win.rec.values
    g = wf.groupby("rec")
    agg = pd.concat({"mean": g.mean(), "med": g.median(), "p10": g.quantile(0.1), "p90": g.quantile(0.9), "std": g.std()}, axis=1)
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    rec = win.groupby("rec").agg(label=("label", "first"), split=("split", "first"), age=("age", "first"), nwin=("idx", "size"))
    D = rec.join(agg).reset_index()
    D.to_parquet(OUT / "feat_rec.parquet")
    cols = [c for c in D.columns if c not in ("rec", "label", "split")]
    tr, te = D[D.split == "train"].reset_index(drop=True), D[D.split == "eval"].reset_index(drop=True)
    print("registrazioni train", len(tr), "(patol.", int(tr.label.sum()), ") test", len(te), "(patol.", int(te.label.sum()), ")", flush=True)

    def model():
        return HistGradientBoostingClassifier(max_iter=600, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=20,
                                              l2_regularization=1.0, class_weight="balanced", random_state=0)
    oof = np.zeros(len(tr))
    for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(tr, tr.label)):
        oof[b] = model().fit(tr.loc[a, cols], tr.label[a]).predict_proba(tr.loc[b, cols])[:, 1]
    ths = np.linspace(0.05, 0.95, 91)
    thr = float(ths[np.argmax([balanced_accuracy_score(tr.label, oof >= t) for t in ths])])
    clf = model().fit(tr[cols], tr.label)
    p = clf.predict_proba(te[cols])[:, 1]
    res = {"oof_auroc": roc_auc_score(tr.label, oof), "oof_ba": balanced_accuracy_score(tr.label, oof >= thr), "thr": thr,
           "test_auroc": roc_auc_score(te.label, p), "test_ba": balanced_accuracy_score(te.label, p >= thr),
           "test_acc": float(((p >= thr) == te.label).mean()), "n_test": len(te)}
    print(json.dumps(res, indent=1))
    pd.DataFrame({"rec": tr.rec, "y": tr.label, "p": oof}).to_csv(OUT / "oof_train.csv", index=False)
    pd.DataFrame({"rec": te.rec, "y": te.label, "p": p}).to_csv(OUT / "test.csv", index=False)
    json.dump(res, open(OUT / "result.json", "w"), indent=1)
    pickle.dump({"model": clf, "cols": cols, "thr": thr, "names": names}, open(OUT / "model.pkl", "wb"))


if __name__ == "__main__":
    main()

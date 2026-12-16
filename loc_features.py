"""Sede delle punte (loc, 5 classi) con misure topografiche + gradient boosting; CV 9 fold per paziente (stessi fold della VLM).

Per ogni punta vEpiSet (finestra 4 s, 250 Hz): riferimento medio, filtro 3-30 Hz, istante di massima potenza di campo globale
(GFP) nella finestra; misure per canale: valore e |valore| normalizzati al picco, ampiezza picco-picco locale (±100 ms),
line length, potenze relative per banda; stesse misure in montaggio LB18; riassunti regionali.
Confronto onesto sulle stesse punte con la VLM (M1, OOF 9 fold, result.json clean_en loc) e fusione 50/50.
Uscita: runs/loc_feat/{oof.csv,result.json}. Uso: python loc_features.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, welch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, recall_score

W = Path("D:/EEG-work")
OUT = W / "runs/loc_feat"
FS = 250
CH = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"]
REG = {"front": ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz"], "temp": ["T3", "T4", "T5", "T6", "F7", "F8"],
       "cp": ["C3", "C4", "Cz", "P3", "P4", "Pz"], "occ": ["O1", "O2", "P3", "P4", "T5", "T6"]}
LOC = {"Frontal-IED": 0, "Temporal-IED": 1, "Centro-Parietal-IED": 2, "Occipital-IED": 3, "Generalized-IED": 4}
SOS = butter(4, [3, 30], btype="bandpass", fs=FS, output="sos")


def feats(X):
    """X [B,19,T] µV -> [B,F]"""
    import render as R
    x = X.astype(np.float32)
    x = x - x.mean(1, keepdims=True)                      # riferimento medio
    f = sosfiltfilt(SOS, x, axis=-1)
    gfp = f.std(1)                                         # [B,T]
    T = x.shape[-1]
    gfp[:, :25] = 0; gfp[:, T - 25:] = 0
    t0 = gfp.argmax(1)
    B = len(x)
    v = f[np.arange(B), :, t0]                             # topografia al picco [B,19]
    nv = v / (np.abs(v).max(1, keepdims=True) + 1e-6)
    seg = np.stack([f[b, :, max(t0[b] - 25, 0):t0[b] + 25] for b in range(B)])  # ±100 ms
    ptp = seg.max(-1) - seg.min(-1); nptp = ptp / (ptp.max(1, keepdims=True) + 1e-6)
    ll = np.abs(np.diff(seg, axis=-1)).sum(-1); nll = ll / (ll.max(1, keepdims=True) + 1e-6)
    bp = X[:, R._A].astype(np.float32) - X[:, R._B].astype(np.float32)
    fb = sosfiltfilt(SOS, bp, axis=-1)
    segb = np.stack([fb[b, :, max(t0[b] - 25, 0):t0[b] + 25] for b in range(B)])
    pb = segb.max(-1) - segb.min(-1); npb = pb / (pb.max(1, keepdims=True) + 1e-6)
    vb = fb[np.arange(B), :, t0]; nvb = vb / (np.abs(vb).max(1, keepdims=True) + 1e-6)
    fr, P = welch(x, fs=FS, nperseg=250, axis=-1)
    tot = P[..., (fr >= 1) & (fr < 45)].sum(-1) + 1e-9
    rel = [P[..., (fr >= a) & (fr < b)].sum(-1) / tot for a, b in ((1, 4), (4, 8), (8, 13), (13, 30))]
    ix = {c: i for i, c in enumerate(CH)}
    regs = []
    for arr in (np.abs(nv), nptp, nll):
        regs += [arr[:, [ix[c] for c in cs]].mean(1, keepdims=True) for cs in REG.values()]
    lat = [(np.abs(nv)[:, [ix[a] for a in L]].mean(1) - np.abs(nv)[:, [ix[b] for b in Rr]].mean(1))[:, None]
           for L, Rr in ((["Fp1", "F3", "C3", "P3", "O1", "F7", "T3", "T5"], ["Fp2", "F4", "C4", "P4", "O2", "F8", "T4", "T6"]),)]
    spread = [(np.abs(nv) > t).mean(1, keepdims=True) for t in (0.3, 0.5, 0.7)] + [(nptp > t).mean(1, keepdims=True) for t in (0.3, 0.5, 0.7)]
    return np.concatenate([nv, np.abs(nv), nptp, nll, npb, nvb, np.abs(nvb), *rel, *regs, *lat, *spread,
                           (t0 / T)[:, None], np.log(ptp.max(1, keepdims=True) + 1)], 1).astype(np.float32)


def vlm_oof():
    rows = []
    for k in range(9):
        base = "final_colab_zip/eeg_final" if k < 6 else "final_runpod"
        r = json.loads((W / f"runs/{base}/fold{k}/Qwen3-VL-4B-Instruct_fold{k}/result.json").read_text())["clean_en"]["loc"]
        rows += [{"idx": int(i), "fold": k, **{f"v{c}": p[c] for c in range(5)}} for (_, i), p in zip(r["_id"], r["_p"])]
    return pd.DataFrame(rows).set_index("idx")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(W / "vepiset/meta.csv")
    p = m[m.label == 1].reset_index(drop=True)
    y = p.subtype.map(LOC).values
    X = np.load(W / "vepiset/X.npy", mmap_mode="r")
    F = np.concatenate([feats(np.asarray(X[p.idx.values[i:i + 256]])) for i in range(0, len(p), 256)])
    print("misure", F.shape, flush=True)
    folds = json.loads((W / "vepiset/folds.json").read_text())
    oof = np.full((len(p), 5), np.nan)
    for f in folds:
        te = p.subject.isin(f["test"]).values
        tr = p.subject.isin(f["train"]).values  # niente pazienti di validazione/test del fold
        clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=15,
                                             l2_regularization=1.0, class_weight="balanced", random_state=0)
        clf.fit(F[tr], y[tr])
        pr = np.zeros((te.sum(), 5))
        pr[:, clf.classes_] = clf.predict_proba(F[te])
        oof[te] = pr
        print(f"fold {f['fold']}: test {te.sum()} BA {balanced_accuracy_score(y[te], pr.argmax(1)):.3f}", flush=True)
    ok = ~np.isnan(oof).any(1)
    V = vlm_oof()
    d = pd.DataFrame(oof, columns=[f"f{c}" for c in range(5)]).assign(idx=p.idx.values, y=y, subject=p.subject.values)[ok].set_index("idx")
    d = d.join(V, how="inner")
    Pf, Pv = d[[f"f{c}" for c in range(5)]].values, d[[f"v{c}" for c in range(5)]].values
    res = {"n": int(len(d)), "feat_BA": balanced_accuracy_score(d.y, Pf.argmax(1)), "vlm_BA": balanced_accuracy_score(d.y, Pv.argmax(1))}
    for w in (0.3, 0.5, 0.7):
        res[f"fusion_{w}_BA"] = balanced_accuracy_score(d.y, (w * Pf + (1 - w) * Pv).argmax(1))
    res["recall_feat"] = recall_score(d.y, Pf.argmax(1), average=None).round(3).tolist()
    res["recall_vlm"] = recall_score(d.y, Pv.argmax(1), average=None).round(3).tolist()
    res["recall_fusion_0.5"] = recall_score(d.y, (Pf + Pv).argmax(1), average=None).round(3).tolist()
    d.to_csv(OUT / "oof.csv")
    # modello finale per l'app: tutte le punte etichettate
    import pickle
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=15,
                                         l2_regularization=1.0, class_weight="balanced", random_state=0).fit(F, y)
    pickle.dump({"model": clf, "fs": FS, "n_times": 1000, "classes": list(LOC)}, open(OUT / "model.pkl", "wb"))
    from sklearn.metrics import recall_score as RS
    P5 = (Pf + Pv) / 2
    res["app_entry"] = {"n": int(len(d)), "balanced_accuracy": round(float(balanced_accuracy_score(d.y, P5.argmax(1))), 4),
                        "recall_per_class": RS(d.y, P5.argmax(1), average=None).round(4).tolist(),
                        "rule": "OOF 9 fold per paziente, fusione 50/50 immagini (M1) + misure topografiche"}
    np.save(OUT / "F.npy", F)
    (OUT / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

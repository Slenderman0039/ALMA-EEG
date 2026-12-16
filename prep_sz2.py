"""Crisi v2: molti piu' esempi per train/val (finestre di crisi ogni 1 s, piu' negative per file); TEST identico a sz/
(stesse finestre e id della VLM) per un confronto onesto. Uscita D:/EEG-work/sz2/{Xpre.npy [N,18,1000], meta.csv}."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

W = "D:/EEG-work"
FS, WIN = 200, 2000
TEST = {"chb03", "chb10", "chb19", "chb23", "PN05", "PN13"}
VAL = {"chb05", "PN09"}


def pre(b):  # identica a make_sz.pre (make_sz.py esegue codice all'import)
    from scipy.signal import butter, resample_poly, sosfiltfilt
    sos = butter(4, [0.5, 45.0], btype="bandpass", fs=200, output="sos")
    b = b.astype(np.float32) - np.median(b, axis=-1, keepdims=True)
    b = resample_poly(sosfiltfilt(sos, b, axis=-1, padtype="even", padlen=400), 1, 2, axis=-1)
    return np.clip(b / 50.0, -20, 20).astype(np.float16)


def windows(x, szs, rng, nneg):
    n, out = x.shape[1], []
    for s, e in szs:
        for t in range(int((s + 2) * FS), min(int((e - 2) * FS), n) - WIN + 1, FS):
            out.append((t, 1))
    ok = np.ones(n, bool)
    for s, e in szs:
        ok[max(0, int((s - 300) * FS)):int((e + 300) * FS)] = False
    starts = [t for t in range(60 * FS, n - WIN, WIN) if ok[t:t + WIN].all()]
    for t in (sorted(rng.choice(starts, min(nneg, len(starts)), replace=False)) if starts else []):
        out.append((int(t), 0))
    return out


def load_sie(path):
    """Siena: solo i 19 canali, ricampionamento per canale in float32 (file di ore: niente copie float64 di tutti i canali)."""
    from fractions import Fraction
    import mne
    from scipy.signal import resample_poly
    import prep_siena as S
    r = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    names = ["O1" if n == "1" else n for n in (c.strip().replace("EEG ", "") for c in r.ch_names)]
    up = [n.upper() for n in names]
    f = Fraction(FS, int(round(r.info["sfreq"]))).limit_denominator(1000)
    out = []
    for c in S.CH19:
        ch = r.get_data(picks=[up.index(c.upper())])[0].astype(np.float32) * 1e6
        out.append(resample_poly(ch, f.numerator, f.denominator).astype(np.float32))
    return np.stack(out)


def job(args):
    src, pid, path, szs, seed = args
    import render as R
    rng = np.random.default_rng(seed)
    if src == "chb":
        import prep_chbmit as C
        x = C.load(path)
        if x is None:
            return []
        nneg = 120
    else:
        x = load_sie(path)
        x = x[R._A] - x[R._B]
        nneg = 200
    return [(src, pid, str(path).replace("\\", "/").split("/")[-1], t / FS, y, pre(x[:, t:t + WIN])) for t, y in windows(x, szs, rng, nneg)]


def main():
    import os
    from pathlib import Path
    import prep_chbmit as C
    import prep_siena as S
    jobs = []
    recs = [l.strip() for l in (C.ROOT / "RECORDS-WITH-SEIZURES").read_text().splitlines() if l.strip()]
    sz_all = {}
    for p in sorted({r.split("/")[0] for r in recs}):
        sz_all.update(C.seizures((C.ROOT / p / f"{p}-summary.txt").read_text(errors="ignore")))
    for k, rec in enumerate(recs):
        p, fn = rec.split("/")
        if p in TEST:
            continue
        szs = [(s, e) for s, e in sz_all.get(fn, []) if e is not None]
        if szs:
            jobs.append(("chb", p, C.ROOT / rec, szs, k))
    for pdir in sorted(S.ROOT.glob("PN*")):
        if pdir.name in TEST:
            continue
        sz = S.parse(next(pdir.glob("Seizures-list-*.txt")).read_text(errors="ignore"), [e.name for e in pdir.glob("*.edf")])
        for k, edf in enumerate(sorted(pdir.glob("*.edf"))):
            jobs.append(("sie", pdir.name, edf, [(s, e) for f, s, e in sz if f == edf.name], 1000 + k))
    rows, X = [], []
    for src, nw in (("chb", 6), ("sie", 2)):
        js = [j for j in jobs if j[0] == src]
        with ProcessPoolExecutor(nw) as ex:
            for i, res in enumerate(ex.map(job, js)):
                for src_, pid, fn, t0, y, x in res:
                    rows.append({"src": src_, "src_idx": -1, "patient": pid, "file": fn, "t0": t0, "label": y,
                                 "split": "val" if pid in VAL else "train"})
                    X.append(x)
                if i % 10 == 0:
                    print(f"{src} file {i}/{len(js)} finestre {len(X)}", flush=True)
    old = pd.read_csv(f"{W}/sz/meta.csv")
    te = old[old.split == "test"]
    Xo = np.load(f"{W}/sz/Xpre.npy", mmap_mode="r")
    meta = pd.concat([pd.DataFrame(rows), te.drop(columns=["idx"])], ignore_index=True)
    meta.insert(0, "idx", np.arange(len(meta)))
    os.makedirs(f"{W}/sz2", exist_ok=True)
    np.save(f"{W}/sz2/Xpre.npy", np.concatenate([np.stack(X), np.asarray(Xo[te.idx.values])]))
    meta.to_csv(f"{W}/sz2/meta.csv", index=False)
    print(meta.groupby(["split", "label"]).size().to_dict(), flush=True)
    print("FINE", flush=True)


if __name__ == "__main__":
    main()

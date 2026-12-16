"""CHB-MIT (pediatrico, montaggio bipolare doppia banana) -> finestre 10 s @200 Hz, 18 derivazioni in ordine LB18 (render.py), µV.
Crisi: finestre ogni 5 s dentro la crisi (margine 2 s). Non-crisi: fino a 30 finestre/file lontane >=5 min dalle crisi.
Output D:/EEG-work/chbmit/: X.npy [N,18,2000] float16, meta.csv (idx, patient, file, t0, label)
"""
import re
from pathlib import Path

import mne
import numpy as np
import pandas as pd

ROOT, OUT = Path(r"D:/EEG-data/chbmit"), Path(r"D:/EEG-work/chbmit")
FS, WIN = 200, 2000
REN = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
from render import LB18  # noqa: E402
NEED = [f"{REN.get(a, a)}-{REN.get(b, b)}".upper() for a, b in LB18]


def seizures(summary: str):
    out, cur = {}, None
    for line in summary.splitlines():
        m = re.match(r"File Name:\s*(\S+)", line)
        if m:
            cur = m.group(1); out[cur] = []; continue
        m = re.match(r"Seizure.*Start Time:\s*(\d+)", line)
        if m and cur:
            out[cur].append([int(m.group(1)), None]); continue
        m = re.match(r"Seizure.*End Time:\s*(\d+)", line)
        if m and cur and out[cur]:
            out[cur][-1][1] = int(m.group(1))
    return out


def load(edf):
    r = mne.io.read_raw_edf(edf, preload=True, verbose="ERROR")
    names = [c.upper().split("-0")[0].strip() for c in r.ch_names]  # mne rinomina i duplicati (T8-P8-0)
    idx = []
    for n in NEED:
        if n not in names:
            return None
        idx.append(names.index(n))
    x = r.get_data()[idx] * 1e6
    return mne.filter.resample(x, FS, r.info["sfreq"], verbose="ERROR").astype(np.float32)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    recs = [l.strip() for l in (ROOT / "RECORDS-WITH-SEIZURES").read_text().splitlines() if l.strip()]
    Xs, rows, skipped = [], [], []
    sz_all = {}
    for p in sorted({r.split("/")[0] for r in recs}):
        sz_all.update(seizures((ROOT / p / f"{p}-summary.txt").read_text(errors="ignore")))
    for rec in recs:
        p, fn = rec.split("/")
        x = load(ROOT / rec)
        szs = [(s, e) for s, e in sz_all.get(fn, []) if e is not None]
        if x is None or not szs:
            skipped.append(rec); continue
        n = x.shape[1]
        for s, e in szs:
            for t in range(int((s + 2) * FS), min(int((e - 2) * FS), n) - WIN + 1, 5 * FS):
                Xs.append(x[:, t:t + WIN].astype(np.float16)); rows.append({"patient": p, "file": fn, "t0": t / FS, "label": 1})
        ok = np.ones(n, bool)
        for s, e in szs:
            ok[max(0, int((s - 300) * FS)):int((e + 300) * FS)] = False
        starts = [t for t in range(60 * FS, n - WIN, WIN) if ok[t:t + WIN].all()]
        for t in sorted(rng.choice(starts, min(30, len(starts)), replace=False)) if starts else []:
            Xs.append(x[:, t:t + WIN].astype(np.float16)); rows.append({"patient": p, "file": fn, "t0": t / FS, "label": 0})
        print(rec, "crisi", len(szs), flush=True)
    meta = pd.DataFrame(rows); meta.insert(0, "idx", np.arange(len(meta)))
    np.save(OUT / "X.npy", np.stack(Xs)); meta.to_csv(OUT / "meta.csv", index=False)
    print("saltati", skipped)
    print("done", len(meta), meta.groupby("label").size().to_dict(), meta.groupby("patient").label.sum().to_dict())


if __name__ == "__main__":
    main()

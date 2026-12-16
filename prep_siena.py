"""Siena Scalp EEG -> finestre 10 s @200 Hz, 19 canali (CH19), µV: crisi vs non-crisi, con lobo/lato del paziente.

- crisi: finestre con passo 5 s interamente dentro la crisi (margine 2 s)
- non-crisi: fino a 60 finestre per file, a >= 5 min da ogni crisi
Correzione errata noto: se una crisi supera 10 min si assume un errore d'ora (-1 h).
Output D:/EEG-work/siena/: X.npy [N,19,2000] float16, meta.csv
"""
from __future__ import annotations

import re
from pathlib import Path

import mne
import numpy as np
import pandas as pd

ROOT = Path(r"D:/EEG-data/siena")
OUT = Path(r"D:/EEG-work/siena")
CH19 = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"]
FS, WIN = 200, 2000


def hms(s: str) -> int:
    h, m, sec = [int(v) for v in re.findall(r"\d+", s)[:3]]  # tollera refusi ("04 oppure 11": primo valore)
    return h * 3600 + m * 60 + sec


def parse(txt: str, files: list[str]):
    """Parser riga per riga (i file Siena hanno formati e refusi diversi). Ritorna [(file, start_s, end_s)]."""
    import difflib
    out, cur, reg, st = [], None, None, None
    for line in txt.splitlines():
        l = line.strip()
        low = l.lower()
        if low.startswith("file name"):
            name = l.split(":", 1)[1].strip()
            name = re.sub(r"^PNO", "PN0", name)
            cur = name if name in files else (difflib.get_close_matches(name, files, n=1, cutoff=0.5) or [None])[0]
        elif low.startswith("registration start"):
            reg = hms(l.split(":", 1)[1])
        elif "start time" in low and not low.startswith("registration"):
            st = hms(l.split(":", 1)[1])
        elif "end time" in low and not low.startswith("registration") and st is not None:
            en = hms(l.split(":", 1)[1])
            if cur and reg is not None:
                s_rel, e_rel = (st - reg) % 86400, (en - reg) % 86400
                if e_rel - s_rel > 600:
                    e_rel -= 3600
                if 0 < e_rel - s_rel <= 600:
                    out.append((cur, s_rel, e_rel))
            st = None
    return out


def load(path):
    r = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    names = [c.strip().replace("EEG ", "") for c in r.ch_names]
    names = ["O1" if n == "1" else n for n in names]
    up = [n.upper() for n in names]
    x = r.get_data()[[up.index(c.upper()) for c in CH19]] * 1e6
    return mne.filter.resample(x, FS, r.info["sfreq"], verbose="ERROR").astype(np.float32)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    info = pd.read_csv(ROOT / "subject_info.csv", skipinitialspace=True)
    info.columns = [c.strip() for c in info.columns]
    rng = np.random.default_rng(0)
    Xs, rows = [], []
    for pdir in sorted(ROOT.glob("PN*")):
        pid = pdir.name
        txt = next(pdir.glob("Seizures-list-*.txt")).read_text(errors="ignore")
        sz = parse(txt, [e.name for e in pdir.glob("*.edf")])
        meta_p = info[info.patient_id == pid].iloc[0]
        for edf in sorted(pdir.glob("*.edf")):
            x = load(edf)
            n = x.shape[1]
            szs = [(s, e) for f, s, e in sz if f == edf.name]
            for s, e in szs:  # finestre di crisi
                for t in range(int((s + 2) * FS), min(int((e - 2) * FS), n) - WIN + 1, 5 * FS):
                    Xs.append(x[:, t:t + WIN].astype(np.float16))
                    rows.append({"patient": pid, "file": edf.name, "t0": t / FS, "label": 1})
            ok = np.ones(n, bool)
            for s, e in szs:
                ok[max(0, int((s - 300) * FS)):int((e + 300) * FS)] = False
            starts = [t for t in range(60 * FS, n - WIN, WIN) if ok[t:t + WIN].all()]
            for t in sorted(rng.choice(starts, min(60, len(starts)), replace=False)) if starts else []:
                Xs.append(x[:, t:t + WIN].astype(np.float16))
                rows.append({"patient": pid, "file": edf.name, "t0": t / FS, "label": 0})
            print(pid, edf.name, "crisi", len(szs), flush=True)
    meta = pd.DataFrame(rows).merge(info[["patient_id", "age_years", "localization", "lateralization", "seizure"]],
                                    left_on="patient", right_on="patient_id", how="left")
    meta.insert(0, "idx", np.arange(len(meta)))
    np.save(OUT / "X.npy", np.stack(Xs))
    meta.to_csv(OUT / "meta.csv", index=False)
    print("done", len(meta), meta.groupby("label").size().to_dict(), meta.groupby("patient").label.sum().to_dict())


if __name__ == "__main__":
    main()

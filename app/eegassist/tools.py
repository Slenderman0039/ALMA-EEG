"""Strumenti di valutazione: domande fisse al modello -> risultati strutturati con verdetto a 3 livelli."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import images as I

TOOLS = ["ied", "loc", "sz", "abn", "iiic"]
WIN = {"ied": 4.0, "loc": 4.0, "sz": 10.0, "abn": 10.0, "iiic": 10.0}
LOC_KEYS = ["frontal", "temporal", "centro_parietal", "occipital", "generalized"]
IIIC_KEYS = ["seizure", "lpd", "gpd", "lrda", "grda", "other"]
EXPERIMENTAL = {"abn", "iiic"}
CHUNK = 24          # finestre EDF renderizzate per volta (memoria)
MAX_SUB = 60        # finestre campionate per abn/iiic/loc su registrazioni lunghe


class Thresholds:
    def __init__(self, path: Path):
        self.d = json.loads(Path(path).read_text(encoding="utf-8"))

    @property
    def version(self) -> str:
        return self.d["version"]

    def verdict(self, key: str, p: float) -> str:
        lo, hi = self.d[key]["band"]
        if p >= hi:
            return "positive"
        if p < lo:
            return "negative"
        return "uncertain"

    def key(self, tool: str, photo: bool = False) -> str:
        """Per le foto vere si usa la soglia tarata sulle foto ('<tool>_photo'), se presente."""
        return f"{tool}_photo" if photo and f"{tool}_photo" in self.d else tool

    def reliability(self) -> dict:
        keys = ("auroc", "sensitivity", "specificity", "balanced_accuracy", "uncertain_rate", "accuracy_outside_band", "n")
        out = {k: {m: self.d[k].get(m) for m in keys} for k in ("ied", "ied_fused", "sz", "abn")}
        out["loc"] = {"balanced_accuracy": self.d["loc"]["balanced_accuracy"], "n": self.d["loc"]["n"]}
        out["iiic"] = {"balanced_accuracy": self.d["iiic"]["balanced_accuracy"], "n": self.d["iiic"]["n"]}
        for k in ("abn_rec", "sz_fused"):  # modelli sul segnale (EDF), se presenti
            if k in self.d:
                out[k] = {m: self.d[k].get(m) for m in keys}
        if "loc_fused" in self.d:
            out["loc_fused"] = {"balanced_accuracy": self.d["loc_fused"]["balanced_accuracy"], "n": self.d["loc_fused"]["n"]}
        if "iiic_sig" in self.d:
            out["iiic_sig"] = {"balanced_accuracy": self.d["iiic_sig"]["balanced_accuracy"], "n": self.d["iiic_sig"]["n"]}
        return out


def normalize_tools(tools) -> list[str]:
    if tools in (None, "", "full", ["full"]):
        return list(TOOLS)
    t = [x for x in (tools.split(",") if isinstance(tools, str) else tools) if x in TOOLS]
    if "loc" in t and "ied" not in t:
        t.insert(0, "ied")  # la sede si valuta solo sui tratti con punte
    if not t:
        raise I.InputError("tools", "Nessuno strumento valido selezionato.", "No valid tool selected.")
    return [x for x in TOOLS if x in t]


class _Progress:
    def __init__(self, cb, total):
        self.cb, self.total, self.done = cb, max(total, 1), 0

    def stage(self, name):
        if self.cb:
            self.cb(self.done / self.total, name)

    def step(self, n=1, name=None):
        self.done += n
        if self.cb:
            self.cb(min(self.done / self.total, 0.999), name)


def _merge_events(wins, key="verdict"):
    ev, cur = [], None
    for w in wins:
        if w[key] == "positive":
            if cur and abs(w["start"] - cur["end"]) < 1e-6:
                cur["end"], cur["p_max"] = w["end"], max(cur["p_max"], w["p"])
            else:
                cur = {"start": w["start"], "end": w["end"], "p_max": w["p"]}
                ev.append(cur)
        else:
            cur = None
    return ev


def _binary_block(th, key, wins, task):
    ps = [w["p"] for w in wins]
    pmax = max(ps) if ps else 0.0
    blk = {"windows": wins, "p_max": round(pmax, 4), "verdict": th.verdict(key, pmax),
           "n_positive": sum(w["verdict"] == "positive" for w in wins),
           "n_uncertain": sum(w["verdict"] == "uncertain" for w in wins), "threshold_key": key}
    if task in EXPERIMENTAL:
        blk["experimental"] = True
    return blk


def _multi_block(task, wins, keys):
    dist = np.mean([w["probs"] for w in wins], axis=0) if wins else np.zeros(len(keys))
    top = int(np.argmax(dist)) if wins else None
    blk = {"windows": wins, "distribution": [round(float(v), 4) for v in dist], "keys": keys,
           "top": keys[top] if top is not None else None, "top_p": round(float(dist[top]), 4) if top is not None else None}
    if task in EXPERIMENTAL:
        blk["experimental"] = True
    return blk


# ----------------------------------------------------------------------------------- immagine/foto
def run_image(engine, th: Thresholds, img, seconds: float, tools, lang="en", progress=None, cancel=None, alt=None,
              photo: bool = False) -> dict:
    """alt: altre versioni della stessa immagine (es. foto intera oltre a quella raddrizzata): probabilità mediate.
    photo: foto vera (non file/PDF): soglie tarate sulle foto, se il modello le ha."""
    tools = normalize_tools(tools)
    alt = list(alt or [])
    plan = {t: I.split(img, seconds, WIN[t]) for t in tools if t != "loc"}
    alt_plan = {t: [I.split(a, seconds, WIN[t]) for a in alt] for t in plan}
    alt_plan = {t: [sg for sg in v if len(sg) == len(plan[t])] for t, v in alt_plan.items()}  # solo viste allineate
    pr = _Progress(progress, sum(len(v) * (1 + len(alt_plan[t])) for t, v in plan.items()) + (4 if "loc" in tools else 0))
    res = {"kind": "image", "seconds": float(seconds), "tools": {}, "views": 1 + len(alt), "photo": bool(photo)}
    for t in [x for x in tools if x != "loc"]:
        pr.stage(t)
        segs = plan[t]
        probs = np.asarray(engine.ask(t, [im for _, _, im in segs], lang, cancel=cancel), dtype=float)
        pr.step(len(segs), t)
        for asg in alt_plan[t]:
            probs = probs + np.asarray(engine.ask(t, [im for _, _, im in asg], lang, cancel=cancel), dtype=float)
            pr.step(len(asg), t)
        probs = probs / (1 + len(alt_plan[t]))
        if t in ("ied", "sz", "abn"):
            k = th.key(t, photo)
            wins = [{"start": s, "end": e, "p": round(float(p[1]), 4), "verdict": th.verdict(k, float(p[1]))} for (s, e, _), p in zip(segs, probs)]
            blk = _binary_block(th, t, wins, k)
            if t == "abn":  # globale: media sui tratti
                pm = float(np.mean([w["p"] for w in wins]))
                blk.update(p_mean=round(pm, 4), verdict=th.verdict("abn", pm))
            res["tools"][t] = blk
        else:
            wins = [{"start": s, "end": e, "probs": [round(float(v), 4) for v in p]} for (s, e, _), p in zip(segs, probs)]
            res["tools"][t] = _multi_block(t, wins, IIIC_KEYS)
    if "loc" in tools:
        pr.stage("loc")
        cand = [w for w in res["tools"]["ied"]["windows"] if w["verdict"] != "negative"]
        if not cand:
            res["tools"]["loc"] = {"skipped": "no_ied", "keys": LOC_KEYS}
        else:
            segs = {s: im for s, _, im in plan["ied"]}
            probs = engine.ask("loc", [segs[w["start"]] for w in cand], lang, cancel=cancel)
            wins = [{"start": w["start"], "end": w["end"], "probs": [round(float(v), 4) for v in p]} for w, p in zip(cand, probs)]
            res["tools"]["loc"] = _multi_block("loc", wins, LOC_KEYS)
        pr.step(4, "loc")
    res["summary"] = summary(res)
    return res


# ----------------------------------------------------------------------------------- segnale EDF
def run_edf(engine, th: Thresholds, rec, tools, lang="en", progress=None, cancel=None, use_signal=True) -> dict:
    from . import signal as S
    from . import sigmodels as SM
    tools = normalize_tools(tools)
    sig = {t: use_signal and SM.available(t) and (k in th.d)
           for t, k in (("abn", "abn_rec"), ("iiic", "iiic_sig"), ("sz", "sz_fused"), ("loc", "loc_fused"))}
    scale = S.rec_scale(rec)
    w4, w10 = S.windows(rec, 4.0), S.windows(rec, 10.0)
    sub10 = [w10[i] for i in np.unique(np.linspace(0, len(w10) - 1, min(MAX_SUB, len(w10))).astype(int))] if w10 else []
    units = {"ied": len(w4), "sz": len(w10), "abn": 1 if sig["abn"] else len(sub10),
             "iiic": len(SM.iiic_starts(rec.duration_s)) if sig["iiic"] else len(sub10), "loc": min(MAX_SUB, len(w4))}
    pr = _Progress(progress, sum(units[t] for t in tools) + (len(w4) // 4 if "ied" in tools and use_signal else 0))
    res = {"kind": "edf", "info": rec.info, "duration_s": round(rec.duration_s, 2), "scale_uv": round(scale, 1), "tools": {}}

    def ask_windows(task, segs, name):
        out = []
        for i in range(0, len(segs), CHUNK):
            chunk = segs[i:i + CHUNK]
            imgs = [S.render(x, rec.fs, scale) for _, _, x in chunk]
            out.append(engine.ask(task, imgs, lang, cancel=cancel))
            pr.step(len(chunk), name)
        return np.concatenate(out) if out else np.zeros((0, 2))

    if "ied" in tools:
        pr.stage("ied")
        pv = ask_windows("ied", w4, "ied")[:, 1] if w4 else np.zeros(0)
        fused = False
        if use_signal and w4 and S.signal_available():
            pr.stage("ied_signal")
            ps = S.ied_signal_probs(rec, [s for s, _, _ in w4], cancel=cancel)
            pr.step(len(w4) // 4, "ied_signal")
            p, fused = 0.5 * pv + 0.5 * ps, True
        else:
            ps, p = None, pv
        key = "ied_fused" if fused else "ied"
        wins = [{"start": s, "end": e, "p": round(float(q), 4), "p_vlm": round(float(v), 4),
                 "p_signal": None if ps is None else round(float(ps[k]), 4), "verdict": th.verdict(key, float(q))}
                for k, ((s, e, _), q, v) in enumerate(zip(w4, p, pv))]
        blk = _binary_block(th, key, wins, "ied")
        blk["events"] = _merge_events(wins)
        blk["per_min"] = round(len(blk["events"]) / max(rec.duration_s / 60, 1e-9), 3)
        blk["fused"] = fused
        res["tools"]["ied"] = blk
    if "loc" in tools:
        pr.stage("loc")
        cand = sorted([w for w in res["tools"]["ied"]["windows"] if w["verdict"] != "negative"], key=lambda w: -w["p"])[:MAX_SUB]
        if not cand:
            res["tools"]["loc"] = {"skipped": "no_ied", "keys": LOC_KEYS}
        else:
            idx = {s: x for s, _, x in w4}
            segs = [(w["start"], w["end"], idx[w["start"]]) for w in cand]
            probs = ask_windows("loc", segs, "loc")
            if sig["loc"]:  # fusione 50/50 con le misure topografiche sul segnale
                probs = 0.5 * probs + 0.5 * SM.loc_probs(rec, [w["start"] for w in cand])
            wins = [{"start": w["start"], "end": w["end"], "probs": [round(float(v), 4) for v in q]} for w, q in zip(cand, probs)]
            res["tools"]["loc"] = _multi_block("loc", wins, LOC_KEYS)
            if sig["loc"]:
                res["tools"]["loc"]["method"] = "fused"
    if "sz" in tools:
        pr.stage("sz")
        qv = ask_windows("sz", w10, "sz")[:, 1] if w10 else np.zeros(0)
        if sig["sz"] and w10:  # crisi: fusione 50/50 immagini + rete sul segnale (sz2)
            ps = SM.sz_probs(rec, [s for s, _, _ in w10], cancel=cancel)
            q, key = 0.5 * qv + 0.5 * ps, "sz_fused"
        else:
            ps, q, key = None, qv, "sz"
        wins = [{"start": s, "end": e, "p": round(float(v), 4), "p_vlm": round(float(a), 4),
                 "p_signal": None if ps is None else round(float(ps[k]), 4), "verdict": th.verdict(key, float(v))}
                for k, ((s, e, _), v, a) in enumerate(zip(w10, q, qv))]
        blk = _binary_block(th, key, wins, "sz")
        blk["events"] = _merge_events(wins)
        blk["fused"] = ps is not None
        res["tools"]["sz"] = blk
    if "abn" in tools:
        pr.stage("abn")
        if sig["abn"] and SM.abn_starts(rec.duration_s):  # giudizio per REGISTRAZIONE: misure cliniche + rete sul segnale
            r = SM.abn_record(rec, cancel=cancel)
            pr.step(1, "abn")
            v = th.verdict("abn_rec", r["p"])
            win = {"start": r["start_s"], "end": r["end_s"], "p": r["p"], "verdict": v}
            blk = _binary_block(th, "abn_rec", [win], "abn")
            blk.update(p_mean=r["p"], verdict=v, method="signal", p_features=r["p_feat"], p_signal=r["p_cnn"], n_windows=r["n_windows"])
            res["tools"]["abn"] = blk
    if "abn" in tools and "abn" not in res["tools"]:
        q = ask_windows("abn", sub10, "abn")[:, 1] if sub10 else np.zeros(0)
        wins = [{"start": s, "end": e, "p": round(float(v), 4), "verdict": th.verdict("abn", float(v))} for (s, e, _), v in zip(sub10, q)]
        blk = _binary_block(th, "abn", wins, "abn")
        pm = float(np.mean(q)) if len(q) else 0.0
        blk.update(p_mean=round(pm, 4), verdict=th.verdict("abn", pm))
        res["tools"]["abn"] = blk
    if "iiic" in tools:
        pr.stage("iiic")
        if sig["iiic"]:  # rete sul segnale su finestre da 50 s (contesto come HMS)
            sw = SM.iiic_windows(rec, cancel=cancel)
            pr.step(len(sw), "iiic")
            wins = [{"start": s, "end": e, "probs": [round(float(v), 4) for v in p]} for s, e, p in sw]
            blk = _multi_block("iiic", wins, IIIC_KEYS)
            blk["method"] = "signal"
        else:
            q = ask_windows("iiic", sub10, "iiic") if sub10 else np.zeros((0, 6))
            wins = [{"start": s, "end": e, "probs": [round(float(v), 4) for v in p]} for (s, e, _), p in zip(sub10, q)]
            blk = _multi_block("iiic", wins, IIIC_KEYS)
        res["tools"]["iiic"] = blk
    res["summary"] = summary(res)
    return res


# ----------------------------------------------------------------------------------- sintesi
def summary(res: dict) -> dict:
    t = res["tools"]
    short = {"positive": "pos", "uncertain": "unc", "negative": "neg"}
    find = [f"{k}_{short[t[k]['verdict']]}" for k in ("ied", "sz", "abn") if k in t]
    if "loc" in t and t["loc"].get("top"):
        find.append("loc_" + t["loc"]["top"])
    if "iiic" in t and t["iiic"].get("top"):
        find.append("iiic_" + t["iiic"]["top"])
    core = [t[k]["verdict"] for k in ("ied", "sz") if k in t]
    if "positive" in core:
        level = "red"
    elif "uncertain" in core or ("abn" in t and t["abn"]["verdict"] == "positive"):
        level = "yellow"
    elif core:
        level = "green"
    else:
        level = "yellow" if "abn" in t and t["abn"]["verdict"] != "negative" else "green"
    return {"level": level, "findings": find}

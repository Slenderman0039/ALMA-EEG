"""Modello unico EEG (VLM + QLoRA) multitask su immagini EEG (montaggio LB-18), domande in italiano e inglese.

Compiti (etichette di esperti; risposta = lettera o sì/no; loss = CE sui logit delle opzioni, con target soft per HMS):
  ied   vEpiSet 4 s : attività epilettiforme sì/no
  loc   vEpiSet 4 s : sede della punta (frontale/temporale/centro-parietale/occipitale/generalizzata)  [solo positivi]
  abn   NMT 10 s    : normale vs patologico (etichetta della registrazione)
  iiic  HMS 10 s    : crisi / LPD / GPD / LRDA / GRDA / altro  (voti esperti -> target soft)
  sz    Siena 10 s  : crisi in corso sì/no
Split: vEpiSet secondo folds.json (fold scelto), NMT train/val interni + eval ufficiale, HMS split per paziente,
Siena per paziente (2 pazienti di test). Le immagini passano per photo_augment con probabilità photo_p.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score, cohen_kappa_score

import render as R
import render_styles as RS  # M2: stili multipli + foto v2 (opzionali)
from train_vlm import collate_list, load_vlm

W = Path(os.environ.get("EEG_WORK", r"D:/EEG-work"))
LETTERS = "ABCDEF"
TASKS = {
    "ied": {"it": "Questa immagine mostra 4 secondi di EEG di superficie in montaggio bipolare longitudinale (doppia banana). "
                  "Domanda: è presente attività epilettiforme? Rispondi solo con A o B.\nA) No\nB) Sì",
            "en": "This image shows a 4-second scalp EEG segment in a longitudinal bipolar montage (double banana). "
                  "Question: Does this EEG segment contain epileptiform activity? Answer only with A or B.\nA) No\nB) Yes",
            "n": 2},
    "loc": {"it": "Questa immagine mostra 4 secondi di EEG con un'anomalia epilettiforme. Dove si trova? Rispondi solo con la lettera.\n"
                  "A) Frontale\nB) Temporale\nC) Centro-parietale\nD) Occipitale\nE) Generalizzata",
            "en": "This 4-second EEG segment contains an epileptiform discharge. Where is it located? Answer only with the letter.\n"
                  "A) Frontal\nB) Temporal\nC) Centro-parietal\nD) Occipital\nE) Generalized",
            "n": 5},
    "abn": {"it": "Questa immagine mostra 10 secondi di EEG di superficie (doppia banana). Il tracciato è normale o patologico? "
                  "Rispondi solo con A o B.\nA) Normale\nB) Patologico",
            "en": "This image shows a 10-second scalp EEG segment (double banana). Is this EEG normal or abnormal? "
                  "Answer only with A or B.\nA) Normal\nB) Abnormal",
            "n": 2},
    "iiic": {"it": "Questa immagine mostra 10 secondi di EEG di un paziente ricoverato (doppia banana). Quale pattern è presente? "
                   "Rispondi solo con la lettera.\nA) Crisi\nB) LPD (scariche periodiche lateralizzate)\nC) GPD (scariche periodiche generalizzate)\n"
                   "D) LRDA (delta ritmica lateralizzata)\nE) GRDA (delta ritmica generalizzata)\nF) Altro",
             "en": "This image shows a 10-second EEG from a hospitalized patient (double banana). Which pattern is present? "
                   "Answer only with the letter.\nA) Seizure\nB) LPD\nC) GPD\nD) LRDA\nE) GRDA\nF) Other",
             "n": 6},
    "sz": {"it": "Questa immagine mostra 10 secondi di EEG di superficie (doppia banana). È in corso una crisi epilettica? "
                 "Rispondi solo con A o B.\nA) No\nB) Sì",
           "en": "This image shows a 10-second scalp EEG segment (double banana). Is an epileptic seizure occurring? "
                 "Answer only with A or B.\nA) No\nB) Yes",
           "n": 2},
}
# contesto 12 s per vEpiSet (env perché i worker DataLoader su Windows reimportano il modulo)
VEP_CTX = os.environ.get("EEG_VEP_CTX") == "1"
AMP = torch.bfloat16 if os.environ.get("EEG_PRECISION") == "bf16" else torch.float16
if VEP_CTX:
    TASKS["ied"]["it"] = ("Questa immagine mostra 12 secondi di EEG di superficie in montaggio bipolare longitudinale (doppia banana); "
                          "i 4 secondi centrali sono evidenziati in giallo. Domanda: nella zona evidenziata è presente attività epilettiforme? "
                          "Rispondi solo con A o B.\nA) No\nB) Sì")
    TASKS["ied"]["en"] = ("This image shows 12 seconds of scalp EEG in a longitudinal bipolar montage (double banana); "
                          "the central 4 seconds are highlighted in yellow. Question: Does the highlighted segment contain epileptiform activity? "
                          "Answer only with A or B.\nA) No\nB) Yes")
    TASKS["loc"]["it"] = TASKS["loc"]["it"].replace("Questa immagine mostra 4 secondi di EEG con un'anomalia epilettiforme.",
                                                    "Questa immagine mostra 12 secondi di EEG; nella zona evidenziata in giallo c'è un'anomalia epilettiforme.")
    TASKS["loc"]["en"] = TASKS["loc"]["en"].replace("This 4-second EEG segment contains an epileptiform discharge.",
                                                    "This 12-second EEG contains an epileptiform discharge in the yellow-highlighted segment.")
LOC = {"Frontal-IED": 0, "Temporal-IED": 1, "Centro-Parietal-IED": 2, "Occipital-IED": 3, "Generalized-IED": 4}
HMS_P = ["p_Seizure", "p_LPD", "p_GPD", "p_LRDA", "p_GRDA", "p_Other"]


def bip(x: np.ndarray, fs: float) -> np.ndarray:
    sos = butter(4, [1.0, 45.0], btype="bandpass", fs=fs, output="sos")
    # 19 canali referenziali -> LB18; 18 canali = gia bipolare in ordine LB18 (CHB-MIT)
    b = x.astype(np.float32) if x.shape[0] == 18 else x[R._A].astype(np.float32) - x[R._B].astype(np.float32)
    b -= np.median(b, axis=-1, keepdims=True)  # niente transitorio di bordo da offset DC
    return sosfiltfilt(sos, b, axis=-1, padtype="even", padlen=min(b.shape[-1] - 1, int(2 * fs))).astype(np.float32)


class Source:
    """Sorgente di finestre: array grezzo [N,19,T] (µV), fs, scala display (99.5° percentile sul train)."""

    def __getstate__(self):  # Windows (spawn): non serializzare l'array mappato, riaprirlo nel worker
        d = self.__dict__.copy(); d["X"] = None
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        self.X = np.load(self.path, mmap_mode="r")

    def __init__(self, path, fs, train_idx, hl=None):
        self.path = str(path)
        self.X = np.load(path, mmap_mode="r")
        self.fs, self.hl = fs, hl
        sample = np.asarray(self.X[np.sort(np.random.default_rng(0).choice(train_idx, min(1500, len(train_idx)), replace=False))])
        # scala "tipica" della sorgente: mediana tra finestre del 99° percentile di |bipolare| (robusta agli artefatti)
        self.scale = float(np.median([np.percentile(np.abs(bip(s, fs)), 99) for s in sample]) / 0.45)

    def window_scale(self, b):
        """Guadagno adattato alla finestra (come il neurologo), limitato a [1/2, 2]x la scala tipica della sorgente."""
        return float(np.clip(np.percentile(np.abs(b), 99) / 0.45, self.scale / 2, self.scale * 2))

    def image(self, i, size, style=None):
        b = bip(np.asarray(self.X[i]), self.fs)
        if style is not None:  # M2: stile grafico di un altro programma EEG
            return RS.render_styled(b, self.fs, self.window_scale(b), size=size, style=style)
        return R.render_waveform(b, self.fs, self.window_scale(b), size=size, hl=self.hl)


def build_items(fold: int, kd_alpha: float = 0.0, kd_run: str | None = None, final: bool = False):
    """Ritorna dict split -> lista di item (task, sorgente, indice, target[n_opzioni]).
    final=True: modello ufficiale, i test di tutte le sorgenti entrano nel train (resta solo la validation del fold)."""
    fx = (lambda a: np.where(np.asarray(a) == "test", "train", np.asarray(a))) if final else (lambda a: np.asarray(a))
    items = {"train": [], "val": [], "test": []}
    srcs = {}
    # vEpiSet (X a 250 Hz, 4 s)
    vm = pd.read_csv(W / "vepiset/meta.csv")
    f = json.loads((W / "vepiset/folds.json").read_text())[fold]
    vsplit = fx(np.where(vm.subject.isin(f["test"]), "test", np.where(vm.subject.isin(f["val"]), "val", "train")))
    if VEP_CTX:
        srcs["vep"] = Source(W / "vepiset/X_ctx_uv.npy", 200, np.flatnonzero(vsplit == "train"), hl=(4.0, 8.0))
    else:
        srcs["vep"] = Source(W / "vepiset/X.npy", 250, np.flatnonzero(vsplit == "train"))
    # distillazione: target train = (1-a)*etichetta + a*prob. OOF del rilevatore sul segnale (mai visto quella finestra)
    teach = None
    if kd_alpha > 0:
        oof = pd.concat([pd.read_csv(f) for f in Path(kd_run or W / "runs/eegdino_v3a").glob("test_fold*.csv")]).set_index("idx").p
        teach = oof.reindex(vm.idx if "idx" in vm else np.arange(len(vm))).values
    for i, (y, st, sp) in enumerate(zip(vm.label, vm.subtype, vsplit)):
        tg = np.eye(2)[y]
        if teach is not None and sp == "train" and not np.isnan(teach[i]):
            tg = (1 - kd_alpha) * tg + kd_alpha * np.array([1 - teach[i], teach[i]])
        items[sp].append(("ied", "vep", i, tg))
        if y == 1:
            items[sp].append(("loc", "vep", i, np.eye(5)[LOC[st]]))
    # NMT (200 Hz, 10 s; train interno 90/10 per registrazione, test = eval ufficiale)
    nw = pd.read_csv(W / "nmt/win.csv")
    recs = nw[nw.split == "train"].groupby("rec").label.first().reset_index()
    val_recs = set(recs.groupby("label", group_keys=False).apply(lambda g: g.sample(frac=0.1, random_state=2611)).rec)
    nsplit = fx(np.where(nw.split == "eval", "test", np.where(nw.rec.isin(val_recs), "val", "train")))
    srcs["nmt"] = Source(W / "nmt/X.npy", 200, np.flatnonzero(nsplit == "train"))
    for i, (y, sp) in enumerate(zip(nw.label, nsplit)):
        items[sp].append(("abn", "nmt", i, np.eye(2)[y]))
    # HMS (200 Hz, 10 s, target soft)
    hm = pd.read_csv(W / "hms/meta.csv")
    hsplit = fx(hm.split.values)
    srcs["hms"] = Source(W / "hms/X.npy", 200, np.flatnonzero(hsplit == "train"))
    for i, (sp, *p) in enumerate(zip(hsplit, *[hm[c] for c in HMS_P])):
        items[sp].append(("iiic", "hms", i, np.array(p, np.float32)))
    # Siena (200 Hz, 10 s; 2 pazienti test, 1 val)
    sm_path = W / "siena/meta.csv"
    if sm_path.exists():
        sm = pd.read_csv(sm_path)
        pats = sorted(sm.patient.unique())
        test_p, val_p = {"PN05", "PN13"}, {"PN09"}
        ssplit = fx(np.where(sm.patient.isin(test_p), "test", np.where(sm.patient.isin(val_p), "val", "train")))
        srcs["sie"] = Source(W / "siena/X.npy", 200, np.flatnonzero(ssplit == "train"))
        for i, (y, sp) in enumerate(zip(sm.label, ssplit)):
            items[sp].append(("sz", "sie", i, np.eye(2)[y]))
    # CHB-MIT (pediatrico, gia bipolare LB18, 200 Hz, 10 s; split per paziente)
    cm_path = W / "chbmit/meta.csv"
    if cm_path.exists():
        cm = pd.read_csv(cm_path)
        test_p, val_p = {"chb03", "chb10", "chb19", "chb23"}, {"chb05"}
        csplit = fx(np.where(cm.patient.isin(test_p), "test", np.where(cm.patient.isin(val_p), "val", "train")))
        srcs["chb"] = Source(W / "chbmit/X.npy", 200, np.flatnonzero(csplit == "train"))
        for i, (y, sp) in enumerate(zip(cm.label, csplit)):
            items[sp].append(("sz", "chb", i, np.eye(2)[y]))
    return items, srcs


class DS(torch.utils.data.Dataset):
    def __init__(self, items, srcs, size, photo_p, seed, lang_p_it=0.5, styles_p=0.0, photo_v2=False, style_split="train"):
        self.items, self.srcs, self.size, self.photo_p, self.seed, self.lang = items, srcs, size, photo_p, seed, lang_p_it
        self.styles_p, self.photo_v2, self.style_split = styles_p, photo_v2, style_split

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        task, src, i, tgt = self.items[k]
        rng = random.Random(int(self.seed) * 1_000_003 + int(k))
        style = None  # con styles_p=0 la sequenza casuale resta identica alla M1 (riproducibilità)
        if self.styles_p and (self.style_split == "heldout" or rng.random() < self.styles_p):
            style = RS.random_style(rng, self.style_split)
        img = self.srcs[src].image(i, self.size, style)
        if self.photo_p and rng.random() < self.photo_p:
            img = (RS.photo_augment_v2 if self.photo_v2 else R.photo_augment)(img, rng)
        lang = "it" if rng.random() < self.lang else "en"
        return img, TASKS[task][lang], task, tgt


def option_logits(model, proc, imgs, prompts, ntok_ids):
    msgs = [[{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": pr}]}] for im, pr in zip(imgs, prompts)]
    texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False) for m in msgs]
    proc.tokenizer.padding_side = "left"
    inp = proc(text=texts, images=[[im] for im in imgs], return_tensors="pt", padding=True).to("cuda")
    inp.pop("token_type_ids", None)
    with torch.autocast("cuda", dtype=AMP):
        out = model(**inp, logits_to_keep=1)
    return out.logits[:, -1, :].float()[:, ntok_ids]  # [B, 6] logit delle lettere A-F


def sample_epoch(items, n, rng, weights):
    by = {}
    for k, it in enumerate(items):
        by.setdefault(it[0], []).append(k)
    out = []
    for t, w in weights.items():
        if t not in by:
            continue
        m = int(n * w)
        pool = by[t]
        if t in ("ied", "sz"):  # bilancia positivi/negativi
            pos = [k for k in pool if items[k][3][1] > 0.5]
            neg = [k for k in pool if items[k][3][1] <= 0.5]
            out += list(rng.choice(pos, m // 2)) + list(rng.choice(neg, m - m // 2))
        elif t == "abn":
            pos = [k for k in pool if items[k][3][1] > 0.5]
            neg = [k for k in pool if items[k][3][1] <= 0.5]
            out += list(rng.choice(pos, m // 2)) + list(rng.choice(neg, m - m // 2))
        else:  # multiclasse (loc, iiic): bilancia per classe (argmax del target), altrimenti impara solo la classe dominante
            cls = {}
            for k in pool:
                cls.setdefault(int(np.argmax(items[k][3])), []).append(k)
            groups = list(cls.values())
            per = rng.integers(0, len(groups), m)
            out += [int(rng.choice(groups[g])) for g in per]
    rng.shuffle(out)
    return [items[k] for k in out]


@torch.no_grad()
def evaluate(model, proc, items, srcs, size, ntok, bs=4, photo=0.0, lang="en", style=None, photo_v2=False):
    model.eval()
    ds = DS(items, srcs, size, photo, 777, 1.0 if lang == "it" else 0.0, styles_p=1.0 if style else 0.0,
            photo_v2=photo_v2, style_split=style or "train")
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=2, collate_fn=collate_list)
    probs = []
    for b in dl:
        lg = option_logits(model, proc, [x[0] for x in b], [x[1] for x in b], ntok)
        for j, x in enumerate(b):
            probs.append(lg[j, :TASKS[x[2]]["n"]].softmax(0).cpu().numpy())
    res = {}
    for t in TASKS:
        idx = [k for k, it in enumerate(items) if it[0] == t]
        if not idx:
            continue
        P = np.stack([probs[k] for k in idx])
        Y = np.stack([items[k][3] for k in idx]).argmax(1)
        if TASKS[t]["n"] == 2:
            res[t] = {"AUROC": float(roc_auc_score(Y, P[:, 1])), "AUPRC": float(average_precision_score(Y, P[:, 1])),
                      "BA@0.5": float(balanced_accuracy_score(Y, P[:, 1] >= 0.5)), "n": len(idx)}
        else:
            pred = P.argmax(1)
            res[t] = {"BA": float(balanced_accuracy_score(Y, pred)), "kappa": float(cohen_kappa_score(Y, pred)), "n": len(idx)}
        res[t]["_p"] = P.tolist()
        res[t]["_y"] = Y.tolist()
        res[t]["_id"] = [[items[k][1], int(items[k][2])] for k in idx]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out", default=r"D:/EEG-work/runs/vlm_multi")
    ap.add_argument("--size", type=int, nargs=2, default=[768, 768])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--samples-per-epoch", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--photo-p", type=float, default=0.4)
    ap.add_argument("--styles-p", type=float, default=0.0, help="M2: probabilità di uno stile grafico casuale per esempio di training")
    ap.add_argument("--photo-v2", action="store_true", help="M2: foto simulate v2 (scena, cornice, prospettiva forte, moiré a colori)")
    ap.add_argument("--max-eval", type=int, default=400, help="item per compito in val/test (0 = tutti)")
    ap.add_argument("--seed", type=int, default=2611)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--weights", default="ied=0.30,loc=0.10,abn=0.20,iiic=0.25,sz=0.15", help="pesi dei compiti nel campionamento")
    ap.add_argument("--test-modes", default="clean_en,clean_it,photo_en")
    ap.add_argument("--stop-after-epoch", type=int, default=-1, help="interrompe dopo questa epoca (stesso schedule LR)")
    ap.add_argument("--eval-only", action="store_true", help="salta il training: valuta l'adattatore gia' in <out>/lora")
    ap.add_argument("--test-full", default="", help="compiti valutati su TUTTO il test (es. ied,loc)")
    ap.add_argument("--max-eval-extra", type=int, default=500, help="cap per compito per clean_it/photo_en")
    ap.add_argument("--vep-ctx", action="store_true", help="vEpiSet con 12 s di contesto (4 s centrali evidenziati)")
    ap.add_argument("--kd-alpha", type=float, default=0.0, help="peso distillazione dal rilevatore IED sul segnale (OOF)")
    ap.add_argument("--final", action="store_true", help="modello ufficiale: train su tutto tranne la validation del fold (niente test)")
    ap.add_argument("--kd-run", default=None, help="cartella con test_fold*.csv (idx,p) dell'insegnante; default eegdino_v3a")
    a = ap.parse_args()
    if a.vep_ctx != VEP_CTX:  # i prompt e i worker leggono la variabile d'ambiente all'import
        raise SystemExit("--vep-ctx richiede EEG_VEP_CTX=1 nell'ambiente (e viceversa)")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    items, srcs = build_items(a.fold, a.kd_alpha, a.kd_run, a.final)
    print({k: len(v) for k, v in items.items()}, {k: round(s.scale, 1) for k, s in srcs.items()}, flush=True)

    def cap(lst, n, full=()):
        if not n:
            return lst
        out = []
        for t in TASKS:
            sub = [x for x in lst if x[0] == t]
            if len(sub) > n and t not in full:
                sub = [sub[i] for i in np.random.default_rng(1).choice(len(sub), n, replace=False)]
            out += sub
        return out
    full = tuple(t for t in a.test_full.split(",") if t)
    val, test = cap(items["val"], a.max_eval), cap(items["test"], a.max_eval, full)
    test_small = cap(items["test"], a.max_eval_extra)  # per italiano/foto basta un sottoinsieme
    model, proc, _, _ = load_vlm(a.model, a.lora_r)
    ntok = [proc.tokenizer.encode(L, add_special_tokens=False)[0] for L in LETTERS]
    assert len(set(ntok)) == 6, ntok
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr)
    steps = a.epochs * a.samples_per_epoch // (a.bs * a.accum)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(steps, 1), pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP == torch.float16)
    weights = {k: float(v) for k, v in (kv.split("=") for kv in a.weights.split(","))}
    out = Path(a.out) / f"{a.model.split('/')[-1]}_fold{a.fold}"
    out.mkdir(parents=True, exist_ok=True)
    best, step = -1.0, 0
    for ep in range(0 if a.eval_only else a.epochs):
        if 0 <= a.stop_after_epoch < ep:
            break
        ep_items = sample_epoch(items["train"], a.samples_per_epoch, rng, weights)
        dl = torch.utils.data.DataLoader(DS(ep_items, srcs, tuple(a.size), a.photo_p, a.seed + ep, styles_p=a.styles_p, photo_v2=a.photo_v2), batch_size=a.bs,
                                         num_workers=a.workers, collate_fn=collate_list)
        model.train()
        t0, tot = time.time(), 0.0
        for i, b in enumerate(dl):
            lg = option_logits(model, proc, [x[0] for x in b], [x[1] for x in b], ntok)
            loss = 0.0
            for j, x in enumerate(b):
                n = TASKS[x[2]]["n"]
                tgt = torch.tensor(x[3], device="cuda", dtype=torch.float32)
                loss = loss - (tgt * F.log_softmax(lg[j, :n], 0)).sum()
            loss = loss / len(b) / a.accum
            scaler.scale(loss).backward()
            tot += loss.item() * a.accum
            if (i + 1) % a.accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if step < steps - 1:
                    sched.step()
                step += 1
            if i % 100 == 0:
                print(f"ep {ep} it {i}/{len(dl)} loss {tot / (i + 1):.4f} {(time.time() - t0) / (i + 1):.2f}s/it", flush=True)
        rv = evaluate(model, proc, val, srcs, tuple(a.size), ntok)
        score = np.mean([v.get("AUROC", v.get("BA")) for v in rv.values()])
        print(f"EPOCH {ep} val", {t: {k: round(v, 3) for k, v in d.items() if not k.startswith("_")} for t, d in rv.items()}, "score", round(score, 4), flush=True)
        if score > best:
            best = score
            (out / "val_best.json").write_text(json.dumps({"epoch": ep, "score": score, "val": rv}))
            model.save_pretrained(out / "lora")
    if a.final:
        (out / "result.json").write_text(json.dumps({"final": True, "val": json.loads((out / "val_best.json").read_text())["val"]}))
        print("FINAL: modello ufficiale salvato in", out / "lora", flush=True)
        return
    model.load_adapter(str(out / "lora"), adapter_name="best")
    model.set_adapter("best")
    modes = {"clean_en": {}, "clean_it": {"lang": "it"}, "photo_en": {"photo": 1.0},
             "photo2_en": {"photo": 1.0, "photo_v2": True}, "style_en": {"style": "heldout"},
             "stylephoto2_en": {"style": "heldout", "photo": 1.0, "photo_v2": True}}
    res = {m: evaluate(model, proc, test if m == "clean_en" else test_small, srcs, tuple(a.size), ntok, **modes[m])
           for m in a.test_modes.split(",")}
    (out / "result.json").write_text(json.dumps(res))
    for k, r in res.items():
        print("TEST", k, {t: {m: round(v, 3) for m, v in d.items() if not m.startswith("_")} for t, d in r.items()}, flush=True)


if __name__ == "__main__":
    main()

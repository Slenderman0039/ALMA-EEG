"""Ramo visivo: VLM (Qwen3-VL-4B / Qwen3.5-4B / Gemma 4 E4B) fine-tuned con QLoRA su immagini EEG di vEpiSet.

Protocollo come arXiv 2611.05538 (vEpiSet, C.3/C.7): finestre 4 s, montaggio LB-18, waveform-only,
prompt "Does this EEG segment contain epileptiform activity? Answer only with yes or no.",
probabilità = softmax sui logit dei token "yes"/"no". Metriche BA (soglia da validazione) / AUPRC / AUROC.
In più: metà dei campioni di training passa per photo_augment (foto di schermo/carta) e il test viene
valutato sia pulito sia "fotografato".
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import average_precision_score, roc_auc_score

import render as R
import render_styles as RS  # M2 (opzionale): stili multipli + foto v2
from train_signal import ba_threshold, metrics

import os
DATA = Path(os.environ.get("EEG_WORK", r"D:/EEG-work")) / "vepiset"
PROMPT = ("This image shows a 4-second scalp EEG segment in a longitudinal bipolar montage (double banana). "
          "Question: Does this EEG segment contain epileptiform activity? Answer only with yes or no.")


def bipolar_all(X250: np.ndarray) -> np.ndarray:
    sos = butter(4, [1.0, 45.0], btype="bandpass", fs=250, output="sos")
    out = np.empty((len(X250), 18, X250.shape[-1]), np.float32)
    for i in range(0, len(X250), 2048):
        b = X250[i:i + 2048].astype(np.float32)
        b = b[:, R._A] - b[:, R._B]
        out[i:i + 2048] = sosfiltfilt(sos, b, axis=-1)
    return out


def collate_list(batch):
    return batch


class EEGImages(torch.utils.data.Dataset):
    def __init__(self, B, y, idx, scale, size, photo_p, seed, styles_p=0.0, photo_v2=False, style_split="train"):
        self.B, self.y, self.idx, self.scale, self.size, self.photo_p = B, y, idx, scale, size, photo_p
        self.seed, self.styles_p, self.photo_v2, self.style_split = seed, styles_p, photo_v2, style_split

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        rng = random.Random(self.seed * 1_000_003 + i)
        style = None  # con styles_p=0 la sequenza casuale è identica alla ricetta provata
        if self.styles_p and (self.style_split == "heldout" or rng.random() < self.styles_p):
            style = RS.random_style(rng, self.style_split)
        if style is not None:
            img = RS.render_styled(np.asarray(self.B[j]), 250, self.scale, size=self.size, style=style)
        else:
            img = R.render_waveform(self.B[j], 250, self.scale, size=self.size)
        if self.photo_p and rng.random() < self.photo_p:
            img = (RS.photo_augment_v2 if self.photo_v2 else R.photo_augment)(img, rng)
        return img, int(self.y[j])


def load_vlm(name: str, lora_r: int):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    import os
    if os.environ.get("EEG_PRECISION") == "bf16":  # GPU Ampere+ (A100/H100): bf16 pieno, niente 4 bit
        model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16, device_map={"": 0},
                                                            attn_implementation="sdpa", use_kernels=False)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    else:  # Turing (2070/T4): QLoRA 4 bit, calcolo fp16
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForImageTextToText.from_pretrained(name, quantization_config=q, dtype=torch.float16,
                                                            device_map={"": 0}, attn_implementation="sdpa", use_kernels=False)
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    proc = AutoProcessor.from_pretrained(name)
    targets = r".*(language_model|text_model).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$|.*merger.*\.(linear_fc1|linear_fc2)$"
    cfg = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05, target_modules=targets, task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    tok = proc.tokenizer
    yes = tok.encode("yes", add_special_tokens=False)[0]
    no = tok.encode("no", add_special_tokens=False)[0]
    return model, proc, yes, no


def build_inputs(proc, imgs):
    msgs = [[{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": PROMPT}]}] for im in imgs]
    texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False) for m in msgs]
    proc.tokenizer.padding_side = "left"
    return proc(text=texts, images=[[im] for im in imgs], return_tensors="pt", padding=True)


def yes_no_logits(model, proc, imgs, yes, no):
    inp = build_inputs(proc, imgs).to("cuda")
    inp.pop("token_type_ids", None)
    with torch.autocast("cuda", dtype=torch.float16):
        out = model(**inp, logits_to_keep=1)
    last = out.logits[:, -1, :].float()
    return torch.stack([last[:, no], last[:, yes]], 1)  # classe 1 = yes


@torch.no_grad()
def predict(model, proc, ds, yes, no, bs):
    model.eval()
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, num_workers=int(os.environ.get("EEG_EVAL_WORKERS", 2)),
                                     collate_fn=collate_list)
    ps = []
    for batch in dl:
        lg = yes_no_logits(model, proc, [b[0] for b in batch], yes, no)
        ps.append(lg.softmax(1)[:, 1].cpu().numpy())
    return np.concatenate(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out", default=r"D:/EEG-work/runs/vlm")
    ap.add_argument("--size", type=int, nargs=2, default=[768, 768])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--samples-per-epoch", type=int, default=4000)
    ap.add_argument("--pos-frac", type=float, default=0.35)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--photo-p", type=float, default=0.5)
    ap.add_argument("--max-eval", type=int, default=0, help="limita le finestre di val/test (0 = tutte)")
    ap.add_argument("--timing-only", action="store_true")
    ap.add_argument("--styles-p", type=float, default=0.0, help="M2: probabilità di stile grafico casuale nel training")
    ap.add_argument("--photo-v2", action="store_true", help="M2: foto simulate v2 nel training")
    ap.add_argument("--seed", type=int, default=2611)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    meta = pd.read_csv(DATA / "meta.csv")
    folds = json.loads((DATA / "folds.json").read_text())
    f = folds[args.fold]
    y = meta.label.values
    Bp = DATA / "B_lb18.npy"
    if not Bp.exists():
        np.save(Bp, bipolar_all(np.load(DATA / "X.npy", mmap_mode="r")))
    B = np.load(Bp, mmap_mode="r")
    tr = np.flatnonzero(meta.subject.isin(f["train"]).values)
    va = np.flatnonzero(meta.subject.isin(f["val"]).values)
    te = np.flatnonzero(meta.subject.isin(f["test"]).values)
    scale = float(np.percentile(np.abs(np.asarray(B[tr[:: max(1, len(tr) // 3000)]])), 99.5))
    print("scale µV", scale, flush=True)
    if args.max_eval:
        r = np.random.default_rng(0)
        va = np.sort(r.choice(va, min(args.max_eval, len(va)), replace=False))
        te = np.sort(r.choice(te, min(args.max_eval, len(te)), replace=False))
    size = tuple(args.size)
    model, proc, yes, no = load_vlm(args.model, args.lora_r)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps = args.epochs * args.samples_per_epoch // (args.bs * args.accum)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(steps, 1), pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(args.seed)
    pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
    out = Path(args.out) / f"{args.model.split('/')[-1]}_fold{args.fold}"
    out.mkdir(parents=True, exist_ok=True)
    best, step = -1.0, 0
    for ep in range(args.epochs):
        n = args.samples_per_epoch
        idx = np.concatenate([rng.choice(pos, int(n * args.pos_frac)), rng.choice(neg, n - int(n * args.pos_frac))])
        rng.shuffle(idx)
        ds = EEGImages(B, y, idx, scale, size, args.photo_p, args.seed + ep, styles_p=args.styles_p, photo_v2=args.photo_v2)
        dl = torch.utils.data.DataLoader(ds, batch_size=args.bs, shuffle=False, num_workers=int(os.environ.get("EEG_TRAIN_WORKERS", 3)),
                                         collate_fn=collate_list,
                                         persistent_workers=False)
        model.train()
        t0, tot = time.time(), 0.0
        for i, batch in enumerate(dl):
            lg = yes_no_logits(model, proc, [b[0] for b in batch], yes, no)
            lab = torch.tensor([b[1] for b in batch], device="cuda")
            loss = F.cross_entropy(lg, lab) / args.accum
            scaler.scale(loss).backward()
            tot += loss.item() * args.accum
            if (i + 1) % args.accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if step < steps - 1:
                    sched.step()
                step += 1
            if i % 50 == 0:
                el = time.time() - t0
                print(f"ep {ep} it {i}/{len(dl)} loss {tot / (i + 1):.4f} {el / (i + 1):.2f}s/it mem {torch.cuda.max_memory_allocated() / 1e9:.1f}GB", flush=True)
            if args.timing_only and i >= 30:
                print("TIMING", (time.time() - t0) / (i + 1), "s/it at bs", args.bs, flush=True)
                return
        pv = predict(model, proc, EEGImages(B, y, va, scale, size, 0, 0), yes, no, 4)
        ap_ = average_precision_score(y[va], pv)
        print(f"EPOCH {ep} val AUPRC {ap_:.4f} AUROC {roc_auc_score(y[va], pv):.4f} ({time.time() - t0:.0f}s)", flush=True)
        if ap_ > best:
            best = ap_
            model.save_pretrained(out / "lora")
            np.save(out / "val_p.npy", pv)
    from peft import PeftModel  # noqa: F401  (il modello migliore è salvato in out/lora)
    model.load_adapter(str(out / "lora"), adapter_name="best")
    model.set_adapter("best")
    pv = np.load(out / "val_p.npy")
    t = ba_threshold(y[va], pv)
    pt = predict(model, proc, EEGImages(B, y, te, scale, size, 0, 0), yes, no, 4)
    ptp = predict(model, proc, EEGImages(B, y, te, scale, size, 1.0, 777), yes, no, 4)
    # M2: foto v2 e stili mai visti (stesse finestre di test)
    sub = np.sort(np.random.default_rng(1).choice(len(te), min(800, len(te)), replace=False))  # extra M2 su sottoinsieme (costo)
    ptp2 = np.full(len(te), np.nan); pts = np.full(len(te), np.nan)
    ptp2[sub] = predict(model, proc, EEGImages(B, y, te[sub], scale, size, 1.0, 778, photo_v2=True), yes, no, 4)
    pts[sub] = predict(model, proc, EEGImages(B, y, te[sub], scale, size, 0.0, 779, styles_p=1.0, style_split="heldout"), yes, no, 4)
    res = {"fold": args.fold, "model": args.model, "scale_uv": scale, "val": metrics(y[va], pv, t), "test_clean": metrics(y[te], pt, t),
           "test_photo": metrics(y[te], ptp, t), "test_photo_v2": metrics(y[te][sub], ptp2[sub], t), "test_style_heldout": metrics(y[te][sub], pts[sub], t),
           "args": vars(args)}
    pd.DataFrame({"idx": te, "y": y[te], "p": pt, "p_photo": ptp, "p_photo_v2": ptp2, "p_style": pts, "thr": t}).to_csv(out / "test.csv", index=False)
    pd.DataFrame({"idx": va, "y": y[va], "p": pv}).to_csv(out / "val.csv", index=False)
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print("RESULT", json.dumps(res["test_clean"]), "PHOTO", json.dumps(res["test_photo"]), flush=True)


if __name__ == "__main__":
    main()

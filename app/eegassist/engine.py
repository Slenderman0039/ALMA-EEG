"""Motore del modello: Qwen3-VL-4B + LoRA EEG. Solo domande fisse (TASKS), nessun testo libero.

4 bit NF4 su GPU Turing (es. RTX 2070), bf16 su Ampere+, fp32 su CPU come ripiego. Un solo uso della GPU alla volta.
"""
from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path

import numpy as np

from . import config as _config  # noqa: F401  (aggiunge eeg/ a sys.path per i moduli di training)

EEG_CHECK = {"n": 2, "en": ("Is this image a trace of a scalp EEG recording, i.e. many parallel horizontal wave channels "
                            "plotted over time? Answer only with A or B.\nA) No\nB) Yes")}


class Cancelled(Exception):
    pass


# Fasi dell'avvio e loro peso sulla barra (somma 1). "base" segue il conteggio reale dei pesi caricati da transformers.
STAGES = [("start", 0.03), ("base", 0.77), ("adapter", 0.06), ("processor", 0.04), ("signal", 0.10)]


class _Track:
    """Avvolge una barra tqdm di transformers e riporta (fatti, totale) a ogni elemento caricato."""

    def __init__(self, inner, total, report):
        self._inner, self._total, self._report, self._n = inner, total or 0, report, 0

    def __iter__(self):
        for x in self._inner:
            self._n += 1
            self._report(self._n, self._total or self._n)
            yield x

    def update(self, n=1):
        self._n += n
        self._report(self._n, self._total or self._n)
        upd = getattr(self._inner, "update", None)
        return upd(n) if upd else None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        close = getattr(self._inner, "close", None)
        if close:
            close()
        return False

    def __getattr__(self, k):
        return getattr(self._inner, k)


def _warm_signal_models(report):
    """Carica in memoria i modelli sul segnale disponibili (prima analisi senza attese). report(frazione)."""
    from . import sigmodels as SM
    tasks = [t for t in ("abn", "iiic", "sz", "loc") if SM.available(t)]
    for i, t in enumerate(tasks):
        if t == "loc":
            SM._loc_model()
        else:
            SM._nets(t)
        report((i + 1) / max(len(tasks), 1))


def sha12(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


class Engine:
    def __init__(self, settings, device=None):
        self.s = settings
        self.device_pref = device
        self.lock = threading.Lock()
        self.model = self.proc = None
        self.ntok = None
        self.status = {"ready": False, "loading": False, "device": None, "gpu": None, "precision": None,
                       "adapter_sha12": None, "adapter_label": settings.adapter_label, "load_s": None, "error": None,
                       "stage": "start", "progress": 0.0, "platform_ready": False, "standby": False, "reloading": False}
        self.idle_s = 600            # dopo 10 minuti senza analisi il modello lascia la GPU (0 = mai)
        self.last_used = time.time()

    # ------------------------------------------------------------------ GPU libera quando il modello non serve
    def _release_gpu(self):
        import gc
        import torch
        from . import sigmodels as SM
        SM._nets.cache_clear()
        SM._loc_model.cache_clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def unload_if_idle(self, now: float | None = None) -> bool:
        """Toglie il modello dalla GPU se inattivo da più di idle_s secondi e nessuna analisi è in corso."""
        now = time.time() if now is None else now
        if self.idle_s <= 0 or self.model is None or now - self.last_used < self.idle_s:
            return False
        if not self.lock.acquire(blocking=False):
            return False
        try:
            self.model = None
            self._release_gpu()
            self.status.update(standby=True)   # 'ready' resta vero: al primo uso il modello torna da solo
            return True
        finally:
            self.lock.release()

    def _ensure_loaded(self):
        """Da chiamare con self.lock acquisito: ricarica il modello se era stato tolto dalla GPU."""
        if self.model is not None:
            return
        self.status.update(reloading=True)
        try:
            self.load()
            self.warm()
        finally:
            self.status.update(reloading=False, standby=False, ready=True, platform_ready=True)

    def start_idle_watch(self):
        import threading as _th

        def loop():
            while True:
                time.sleep(15)
                try:
                    self.unload_if_idle()
                except Exception:  # noqa: BLE001  la sorveglianza non deve mai fermare l'app
                    pass
        _th.Thread(target=loop, daemon=True, name="gpu-idle").start()

    def _stage(self, name: str, frac: float = 0.0):
        """Avanzamento complessivo dell'avvio (0-1), mai all'indietro."""
        if name == "done":
            self.status.update(stage="done", progress=1.0)
            return
        acc = 0.0
        for n, w in STAGES:
            if n == name:
                val = acc + w * min(max(frac, 0.0), 1.0)
                self.status.update(stage=name, progress=round(min(0.99, max(val, self.status.get("progress", 0.0))), 4))
                return
            acc += w

    def warm(self):
        """Dopo il modello immagini: modelli sul segnale in memoria, poi piattaforma pronta."""
        self._stage("signal", 0)
        try:
            _warm_signal_models(lambda f: self._stage("signal", f))
        except Exception as e:  # noqa: BLE001  i modelli sul segnale restano opzionali: l'app parte comunque
            self.status["signal_warning"] = f"{type(e).__name__}: {e}"
        self._stage("done")
        self.status["platform_ready"] = True

    # ------------------------------------------------------------------ caricamento
    def load(self):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        from train_vlm_multi import LETTERS
        self.status.update(loading=True, error=None)
        self._stage("start", 0.5)
        t0 = time.time()
        from transformers.utils import logging as hf_logging

        def _hook(factory, args, kwargs):
            bar = factory(*args, **kwargs)
            if "Loading weights" not in str(kwargs.get("desc", "")):
                return bar
            total = kwargs.get("total") or (len(args[0]) if args and hasattr(args[0], "__len__") else 0)
            return _Track(bar, total, lambda n, tot: self._stage("base", n / max(tot, 1)))
        prev_hook = hf_logging.set_tqdm_hook(_hook)
        try:
            use_cuda = torch.cuda.is_available() and self.device_pref != "cpu"
            if use_cuda:
                cap = torch.cuda.get_device_capability(0)[0]
                self.status["gpu"] = torch.cuda.get_device_name(0)
                if cap >= 8:
                    base = AutoModelForImageTextToText.from_pretrained(self.s.base_model, dtype=torch.bfloat16, device_map={"": 0},
                                                                       attn_implementation="sdpa", use_kernels=False)
                    self.dtype, prec = torch.bfloat16, "bf16"
                else:
                    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                           bnb_4bit_compute_dtype=torch.float16)
                    base = AutoModelForImageTextToText.from_pretrained(self.s.base_model, quantization_config=q, dtype=torch.float16,
                                                                       device_map={"": 0}, attn_implementation="sdpa", use_kernels=False)
                    self.dtype, prec = torch.float16, "4bit-nf4"
                self.dev = torch.device("cuda")
            else:
                base = AutoModelForImageTextToText.from_pretrained(self.s.base_model, dtype=torch.float32, attn_implementation="sdpa",
                                                                   use_kernels=False)
                self.dtype, prec, self.dev = torch.float32, "fp32-cpu", torch.device("cpu")
            self._stage("adapter", 0)
            self.model = PeftModel.from_pretrained(base, str(self.s.adapter_dir), adapter_name=self.s.model_id).eval()
            self.loaded = {self.s.model_id}
            self._stage("processor", 0)
            self.proc = AutoProcessor.from_pretrained(self.s.base_model)
            self.proc.tokenizer.padding_side = "left"
            self.ntok = [self.proc.tokenizer.encode(L, add_special_tokens=False)[0] for L in LETTERS]
            assert len(set(self.ntok)) == 6, self.ntok
            self.status.update(ready=True, device=self.dev.type, precision=prec, model_id=self.s.model_id,
                               adapter_sha12=sha12(self.s.adapter_dir / "adapter_model.safetensors"), load_s=round(time.time() - t0, 1))
        except Exception as e:  # l'app resta viva e mostra l'errore
            self.status.update(ready=False, error=f"{type(e).__name__}: {e}")
            raise
        finally:
            hf_logging.set_tqdm_hook(prev_hook)
            self.status["loading"] = False
        return self

    def switch(self, entry: dict):
        """Attiva un altro adattatore LoRA (il modello base resta in memoria)."""
        with self.lock:
            if entry["id"] not in self.loaded:
                self.model.load_adapter(str(entry["adapter_dir"]), adapter_name=entry["id"])
                self.loaded.add(entry["id"])
            self.model.set_adapter(entry["id"])
            self.model.eval()
            self.status.update(model_id=entry["id"], adapter_label=entry["id"],
                               adapter_sha12=sha12(Path(entry["adapter_dir"]) / "adapter_model.safetensors"))

    # ------------------------------------------------------------------ inferenza
    def _logits(self, images, prompt):
        import torch
        msgs = [[{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}] for im in images]
        texts = [self.proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False) for m in msgs]
        inp = self.proc(text=texts, images=[[im] for im in images], return_tensors="pt", padding=True).to(self.dev)
        inp.pop("token_type_ids", None)
        with torch.no_grad(), torch.autocast(self.dev.type, dtype=self.dtype, enabled=self.dev.type == "cuda"):
            out = self.model(**inp, logits_to_keep=1)
        return out.logits[:, -1, :].float()[:, self.ntok]

    def _run(self, images, prompt, n, progress=None, cancel=None, base=False):
        import contextlib
        import torch
        if not self.status["ready"]:
            raise RuntimeError("model not ready")
        bs = self.s.batch_size if self.dev.type == "cuda" else 1
        out = []
        with self.lock:
            self._ensure_loaded()
            self.last_used = time.time()
            ctx = self.model.disable_adapter() if base else contextlib.nullcontext()
            with ctx:
                for i in range(0, len(images), bs):
                    if cancel and cancel():
                        raise Cancelled()
                    lg = self._logits(images[i:i + bs], prompt)
                    out.append(torch.softmax(lg[:, :n], dim=1).cpu().numpy())
                    if progress:
                        progress(min(1.0, (i + bs) / len(images)))
        self.last_used = time.time()
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, n), np.float32)

    def ask(self, task: str, images, lang: str = "en", progress=None, cancel=None) -> np.ndarray:
        from train_vlm_multi import TASKS
        t = TASKS[task]
        return self._run(list(images), t["it" if lang == "it" else "en"], t["n"], progress, cancel)

    def ask_yesno(self, images, progress=None, cancel=None) -> np.ndarray:
        """Specialista punte (train_vlm.py): domanda sì/no, P(sì) = softmax sui token 'yes'/'no'. Ritorna [N, 2]."""
        import torch
        from train_vlm import PROMPT
        if not hasattr(self, "yn_tok"):
            t = self.proc.tokenizer
            self.yn_tok = [t.encode("no", add_special_tokens=False)[0], t.encode("yes", add_special_tokens=False)[0]]
        images, out, bs = list(images), [], self.s.batch_size if self.dev.type == "cuda" else 1
        with self.lock:
            self._ensure_loaded()
            self.last_used = time.time()
            for i in range(0, len(images), bs):
                if cancel and cancel():
                    raise Cancelled()
                msgs = [[{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": PROMPT}]}] for im in images[i:i + bs]]
                texts = [self.proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False) for m in msgs]
                inp = self.proc(text=texts, images=[[im] for im in images[i:i + bs]], return_tensors="pt", padding=True).to(self.dev)
                inp.pop("token_type_ids", None)
                with torch.no_grad(), torch.autocast(self.dev.type, dtype=self.dtype, enabled=self.dev.type == "cuda"):
                    lg = self.model(**inp, logits_to_keep=1).logits[:, -1, :].float()[:, self.yn_tok]
                out.append(torch.softmax(lg, 1).cpu().numpy())
                if progress:
                    progress(min(1.0, (i + bs) / len(images)))
        return np.concatenate(out).astype(np.float32)

    def is_eeg(self, images) -> np.ndarray:
        """P('è un tracciato EEG') dal modello base (adattatore disattivato)."""
        return self._run(list(images), EEG_CHECK["en"], 2, base=True)[:, 1]

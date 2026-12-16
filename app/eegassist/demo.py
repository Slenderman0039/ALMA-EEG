"""Motore dimostrativo: probabilità finte ma plausibili, per vedere l'app senza GPU né modello. Etichettato 'fake' ovunque."""
from __future__ import annotations

import hashlib
import time

import numpy as np

N = {"ied": 2, "sz": 2, "abn": 2, "loc": 5, "iiic": 6}


class DemoEngine:
    def __init__(self, delay: float = 0.04):
        self.delay = delay
        self.status = {"ready": False, "loading": True, "device": "fake", "gpu": "demo", "precision": "demo",
                       "adapter_sha12": "demo00000000", "adapter_label": "DEMO (dati finti)", "model_id": None, "load_s": 0.0, "error": None,
                       "stage": "start", "progress": 0.0, "platform_ready": False, "standby": False, "reloading": False}
        self.idle_s = 600

    def load(self):
        """Stesse fasi del motore vero, in ~4 s (per provare la schermata di avvio senza GPU)."""
        import os
        from .engine import Engine
        st = Engine._stage
        k = float(os.environ.get("ALMA_DEMO_LOAD_SCALE", "1"))  # solo demo: rallenta per provare la schermata di avvio
        for name, steps in (("start", 3), ("base", 20), ("adapter", 3), ("processor", 2)):
            for i in range(steps + 1):
                st(self, name, i / steps)
                time.sleep(0.04 * k)
        self.status.update(ready=True, loading=False, model_id="alma-eeg")
        return self

    def warm(self):
        from .engine import Engine
        for i in range(6):
            Engine._stage(self, "signal", i / 5)
            time.sleep(0.05)
        Engine._stage(self, "done")
        self.status["platform_ready"] = True

    def switch(self, entry: dict):
        self.status.update(model_id=entry["id"], adapter_label=entry["id"])

    def _seed(self, im) -> int:
        return int(hashlib.md5(im.resize((32, 32)).tobytes()).hexdigest()[:8], 16)

    def ask(self, task, images, lang="en", progress=None, cancel=None):
        out = []
        for k, im in enumerate(images):
            if cancel and cancel():
                from .engine import Cancelled
                raise Cancelled()
            time.sleep(self.delay)
            rng = np.random.default_rng(self._seed(im) + hash(task) % 1000)
            if N[task] == 2:
                p = float(np.clip(rng.beta(0.6, 2.2) if task != "abn" else rng.beta(2, 2), 0.01, 0.99))
                out.append([1 - p, p])
            else:
                v = rng.dirichlet(np.ones(N[task]) * 0.7)
                out.append(v)
            if progress:
                progress((k + 1) / len(images))
        return np.asarray(out, dtype=np.float32)

    def is_eeg(self, images):
        return np.asarray([0.97 if np.asarray(im.convert("L")).std() > 5 else 0.02 for im in images], dtype=np.float32)

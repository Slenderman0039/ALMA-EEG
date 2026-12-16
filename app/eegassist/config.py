"""Impostazioni dell'app ALMA-EEG (percorsi modello, soglie, versione)."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent          # eeg/app
EEG_DIR = APP_DIR.parent                                   # eeg/ (codice di training riusato)
DEFAULT_ADAPTER = Path(r"D:/EEG-work/runs/final_colab_zip/eeg_final/fold5/Qwen3-VL-4B-Instruct_fold5/lora")
VERSION = "1.0.0"

if str(EEG_DIR) not in sys.path:  # riuso di train_vlm_multi / render / analyze_eeg
    sys.path.insert(0, str(EEG_DIR))


@dataclass
class Settings:
    base_model: str = "Qwen/Qwen3-VL-4B-Instruct"
    adapter_dir: Path = DEFAULT_ADAPTER
    adapter_label: str = "fold5-provvisorio"
    thresholds_path: Path = field(default_factory=lambda: APP_DIR / "eegassist" / "thresholds.json")
    hf_home: str = field(default_factory=lambda: os.environ.get("HF_HOME") or ("D:/hf-cache" if Path("D:/hf-cache").exists() else str(Path.home() / ".cache" / "huggingface")))
    eeg_dir: Path = EEG_DIR
    web_dir: Path = field(default_factory=lambda: APP_DIR / "web")
    version: str = VERSION
    batch_size: int = 4
    max_pdf_pages: int = 10
    max_upload_mb: int = 300
    models: list = field(default_factory=list)
    model_id: str = "custom"


def load_models(registry: Path | None = None) -> list[dict]:
    """Voci di models.json con percorsi assoluti; solo quelle il cui adattatore esiste (cartella locale di sviluppo
    o copia scaricata da Hugging Face in hf_subdir, vedi alma_hub)."""
    import json
    import alma_hub
    reg = json.loads((registry or APP_DIR / "eegassist" / "models.json").read_text(encoding="utf-8"))["models"]
    out = []
    for m in reg:
        local = Path(m["adapter_dir"]) if m.get("adapter_dir") else None  # solo sviluppo
        ad = local if local and (local / "adapter_model.safetensors").exists() else None
        if m.get("hf_subdir"):
            ad = alma_hub.resolve(m["hf_subdir"], ad) or ad
        if ad is None:
            continue
        m = dict(m, adapter_dir=ad, thresholds_path=APP_DIR / "eegassist" / m["thresholds"])
        if (m["adapter_dir"] / "adapter_model.safetensors").exists() and m["thresholds_path"].exists():
            out.append(m)
    return out


def load() -> Settings:
    s = Settings()
    s.models = load_models()
    stable = [m for m in s.models if m["status"] == "stable"] or s.models
    if stable:
        s.adapter_dir, s.adapter_label, s.thresholds_path, s.model_id = (stable[0]["adapter_dir"], stable[0]["id"],
                                                                           stable[0]["thresholds_path"], stable[0]["id"])
    if os.environ.get("EEGA_ADAPTER"):
        s.adapter_dir = Path(os.environ["EEGA_ADAPTER"])
        s.adapter_label = os.environ.get("EEGA_ADAPTER_LABEL", s.adapter_dir.parent.name)
    if os.environ.get("ALMA_BASE_MODEL"):  # cartella locale del modello base (scaricata dall'Hub)
        s.base_model = os.environ["ALMA_BASE_MODEL"]
    os.environ.setdefault("HF_HOME", s.hf_home)
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    os.environ.setdefault("EEG_VEP_CTX", "0")
    return s

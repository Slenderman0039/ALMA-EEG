"""Primo avvio: scarica i pesi di ALMA-EEG (circa 1 GB) e il modello base Qwen3-VL-4B (circa 9 GB) nella cache Hugging Face.
Uso: python -m eegassist.fetch"""
from __future__ import annotations

from . import config


def main() -> None:
    s = config.load()  # imposta HF_HOME prima di importare huggingface_hub
    import alma_hub
    from huggingface_hub import snapshot_download
    print(f"Cache: {s.hf_home}")
    print(f"Pesi ALMA-EEG da {alma_hub.REPO} ...", flush=True)
    print("  ->", alma_hub.fetch_all())
    print(f"Modello base {s.base_model} ...", flush=True)
    print("  ->", snapshot_download(s.base_model))
    print("Fatto. Avvia l'app con: python -m eegassist.main")


if __name__ == "__main__":
    main()

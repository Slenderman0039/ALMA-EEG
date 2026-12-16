"""Pesi di ALMA-EEG: percorso locale di sviluppo se esiste, altrimenti copia scaricata dal repository Hugging Face.

Struttura del repository: adapters/<id-modello>/, signal/ied/ (rilevatore punte), signal/app_sig/ (abn, iiic, sz, loc).
Ordine di risoluzione: ALMA_EEG_WEIGHTS/<sub> (cartella scaricata dal launcher ALMA Hub) -> percorso locale di sviluppo
-> copia nella cache Hugging Face. Nessuna rete (local_files_only): il download avviene solo con fetch_all().
Variabili: ALMA_EEG_WEIGHTS, ALMA_EEG_REPO (repository, predefinito sotto), ALMA_EEG_REVISION (tag/commit)."""
from __future__ import annotations

import os
from pathlib import Path

REPO = os.environ.get("ALMA_EEG_REPO", "alemc/ALMA-EEG")
REVISION = os.environ.get("ALMA_EEG_REVISION") or None


def _snapshot(repo_id, **kw):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id, **kw)


def resolve(sub: str, legacy: str | Path | None = None) -> Path | None:
    """Cartella `sub` dei pesi: cartella dell'Hub, poi `legacy`, poi la copia gia' scaricata; altrimenti None."""
    hub = os.environ.get("ALMA_EEG_WEIGHTS")
    if hub and (Path(hub) / sub).is_dir():
        return Path(hub) / sub
    if legacy and Path(legacy).exists():
        return Path(legacy)
    kw = {"allow_patterns": [f"{sub}/*"], "local_files_only": True}
    if REVISION:
        kw["revision"] = REVISION
    try:
        p = Path(_snapshot(REPO, **kw)) / sub
    except Exception:  # noqa: BLE001  (non scaricato / offline)
        return None
    return p if p.exists() else None


def fetch_all() -> Path:
    """Scarica (o aggiorna) tutti i pesi del repository nella cache Hugging Face."""
    kw = {"revision": REVISION} if REVISION else {}
    return Path(_snapshot(REPO, **kw))

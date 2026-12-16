"""Costruisce il rilascio del modulo ALMA-EEG: cartella pesi, zip del codice, manifest alma-module.json con sha256.

Contenuto ammesso: SOLO pesi addestrati e codice/risorse dell'app. Mai dati (EEG, immagini, video, tabelle, array).
Uso: python make_release.py OUT_DIR [--eeg EEG_DIR] [--base-url URL]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).parent))
from module_files import closure  # noqa: E402

VERSION = "1.0.0"
RUNS = Path("D:/EEG-work/runs")
# (sorgente, cartella nel rilascio, file ammessi)
WEIGHTS = [
    (RUNS / "m2_v5/lora", "adapters/alma-eeg", ["adapter_config.json", "adapter_model.safetensors"]),  # modello unico (v5)
    (RUNS / "sig_own_e40_app", "signal/ied", ["config.json", "model_fold*_s*.pt"]),
    (RUNS / "app_sig", "signal/app_sig", ["meta.json", "*.pt", "abn_feat_noage.pkl", "loc_feat.pkl"]),
]
# estensioni che possono contenere dati: vietate ovunque nel rilascio (le immagini dell'interfaccia sono solo .svg/.ico)
FORBIDDEN = {".edf", ".bdf", ".csv", ".tsv", ".npy", ".npz", ".parquet", ".jpg", ".jpeg", ".png", ".heic", ".mp4", ".mov",
             ".avi", ".mkv", ".pdf", ".xlsx", ".xls", ".h5", ".hdf5", ".mat", ".fif", ".log", ".zip"}
# unici file grafici ammessi nel codice (marchio dell'app): ogni altra immagine resta vietata
BRAND_ASSETS = {"app/web/assets/brand/alma-eeg-lockup-dark.png", "app/web/assets/brand/alma-eeg-lockup-light.png"}
RELEASED_MODELS = {"alma-eeg"}
BASE_REPO, BASE_REV = "Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17"
BASE_SNAPSHOT = Path("D:/hf-cache/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots") / BASE_REV
BASE_FILES = ["README.md", "chat_template.json", "config.json", "generation_config.json", "merges.txt",
              "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model.safetensors.index.json",
              "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json", "video_preprocessor_config.json", "vocab.json"]
THRESHOLDS = ["thresholds.json"]
THRESHOLD_KEYS = {"version", "source", "folds", "ied", "ied_fused", "sz", "abn", "loc", "iiic", "experimental", "ied_photo",
                  "abn_rec", "iiic_sig", "loc_fused", "sz_fused"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_no_data(paths) -> None:
    norm = [str(p).replace("\\", "/") for p in paths]
    bad = [n for n in norm if PurePosixPath(n).suffix.lower() in FORBIDDEN and n not in BRAND_ASSETS]
    if bad:
        raise ValueError(f"file non ammessi nel rilascio (possibili dati): {bad}")


def clean_models(reg: dict) -> dict:
    """Registro pubblicato: solo modelli rilasciati, senza percorsi del PC di sviluppo."""
    out = []
    for m in reg["models"]:
        if m["id"] in RELEASED_MODELS:
            out.append({k: v for k, v in m.items() if k != "adapter_dir"})
    return {"_info": reg.get("_info", ""), "models": out}


def clean_thresholds(th: dict) -> dict:
    """Soglie pubblicate: solo le voci in uso (niente storici, niente percorsi locali)."""
    return {k: v for k, v in th.items() if k in THRESHOLD_KEYS}


def build_weights(out: Path) -> list[dict]:
    files = []
    for src, dest, pats in WEIGHTS:
        chosen = sorted({p for pat in pats for p in src.glob(pat)})
        if not chosen:
            raise FileNotFoundError(f"nessun peso in {src}")
        check_no_data(chosen)
        for p in chosen:
            rel = f"{dest}/{p.name}"
            (out / dest).mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out / rel)
            files.append({"path": rel, "sha256": sha256(out / rel), "size": (out / rel).stat().st_size})
    return files


def code_members(eeg: Path) -> dict[str, bytes | Path]:
    """Nome nello zip -> contenuto (Path da copiare o bytes generati)."""
    app = eeg / "app"
    files, _ = closure(eeg)
    members: dict[str, bytes | Path] = {f: eeg / f for f in files}
    members["DejaVuSans.ttf"] = eeg / "DejaVuSans.ttf"
    for p in sorted((app / "web").rglob("*")):
        if p.is_file():
            members[p.relative_to(eeg).as_posix()] = p
    for f in ("pyproject.toml", "uv.lock"):
        members[f"app/{f}"] = app / f
    members["app/eegassist/models.json"] = json.dumps(
        clean_models(json.loads((app / "eegassist/models.json").read_text(encoding="utf-8"))), indent=1, ensure_ascii=False).encode()
    for t in THRESHOLDS:
        members[f"app/eegassist/{t}"] = json.dumps(
            clean_thresholds(json.loads((app / "eegassist" / t).read_text(encoding="utf-8"))), indent=1).encode()
    for f in ("LICENSE", "NOTICE.md", "DejaVu-LICENSE.txt"):
        src = Path(__file__).parent / "legal" / f
        if src.exists():
            members[f] = src
    check_no_data(members)
    return members


def build_code_zip(eeg: Path, out_zip: Path) -> dict:
    members = code_members(eeg)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for name, src in sorted(members.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))  # zip riproducibile
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, src if isinstance(src, bytes) else src.read_bytes())
    return {"path": out_zip.name, "sha256": sha256(out_zip), "size": out_zip.stat().st_size}


def base_model_files(tmp: Path) -> list[dict]:
    """File del modello base alla revisione fissata, con sha256 (dalla copia locale; il README si scarica)."""
    import urllib.request
    out = []
    for f in BASE_FILES:
        p = BASE_SNAPSHOT / f
        if not p.exists():
            tmp.mkdir(parents=True, exist_ok=True)
            p = tmp / f
            urllib.request.urlretrieve(f"https://huggingface.co/{BASE_REPO}/resolve/{BASE_REV}/{f}", p)  # noqa: S310
        out.append({"path": f, "sha256": sha256(p), "size": p.stat().st_size})
    return out


MEDIA = {"icon": Path(__file__).parent / "media" / "alma-icon.svg", "banner": Path(__file__).parent / "media" / "alma-eeg-strip.png"}


def build_media(out: Path) -> dict:
    """Icona e banner del modulo, mostrati dal launcher (verificati sha256 come ogni altro file)."""
    res = {}
    for k, src in MEDIA.items():
        rel = f"media/{k}{src.suffix}"
        (out / "media").mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out / rel)
        res[k] = {"path": rel, "sha256": sha256(out / rel), "size": (out / rel).stat().st_size}
    return res


def manifest(code: dict, weights: list[dict], base_url: str, base_files: list[dict] | None = None, media: dict | None = None) -> dict:
    return {
        "schema": 1, "id": "alma-eeg", "version": VERSION,
        "name": {"it": "ALMA-EEG", "en": "ALMA-EEG"},
        "summary": {"it": "Lettura assistita di EEG (file EDF, immagini, PDF, foto). Strumento di ricerca, non dispositivo medico.",
                    "en": "Assisted EEG review (EDF files, images, PDFs, photos). Research tool, not a medical device."},
        "authors": ["Alessandro Macaluso"], "credits": ["Asia Macaluso (idea del modello / model idea)"],
        "license": {"code": "Apache-2.0", "weights": "CC-BY-NC-4.0"}, "medical_disclaimer": True,
        "base_url": base_url,
        "code": code,
        "weights": {"dir": "weights", "files": weights},
        "base_model": {"repo": BASE_REPO, "revision": BASE_REV, "license": "Apache-2.0",
                       "base_url": f"https://huggingface.co/{BASE_REPO}/resolve/{BASE_REV}", "dir": "base",
                       "files": base_files or []},
        "entry": {"python": "eegassist.main", "cwd": "app"},
        **({"media": media} if media else {}),
        "requirements": {"min_ram_gb": 16, "disk_gb": 16, "python": "3.12", "env_bytes": 5_161_813_238},  # misurato su Windows + CUDA
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--eeg", default=str(Path(__file__).resolve().parents[2] / "eeg"))
    ap.add_argument("--base-url", default="https://huggingface.co/alemc/ALMA-EEG/resolve/main")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    weights = build_weights(out / "weights")
    code = build_code_zip(Path(a.eeg), out / f"alma-eeg-code-{VERSION}.zip")
    m = manifest(code, weights, a.base_url, base_model_files(out / "_tmp"), build_media(out))
    shutil.rmtree(out / "_tmp", ignore_errors=True)
    (out / "alma-module.json").write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")
    tot = sum(f["size"] for f in weights) + code["size"]
    print(f"rilascio in {out}: {len(weights)} file di pesi + codice, {tot / 1e9:.2f} GB")


if __name__ == "__main__":
    main()

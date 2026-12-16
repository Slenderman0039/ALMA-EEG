<p align="center"><img src="docs/alma-eeg-banner.png" alt="ALMA-EEG" width="720"></p>

# ALMA-EEG

ALMA-EEG reads a routine scalp EEG — an EDF/BDF file, a rendered page (PNG/PDF) or a photo of the screen taken with a
phone — and reports five findings, each with a probability, a three-level verdict (positive / uncertain / negative) and
the reliability measured on patients never seen in training.

> **Research use only. Not a medical device.** ALMA-EEG is not cleared or approved by any regulator (EU MDR, FDA or
> others) and must not be used to diagnose, treat or rule out any condition. Every result must be reviewed by a
> qualified clinical neurophysiologist.

**Author:** Alessandro Macaluso · **Model idea:** Asia Macaluso

- Model weights and model card: **[huggingface.co/alemc/ALMA-EEG](https://huggingface.co/alemc/ALMA-EEG)**
- Desktop launcher (recommended way to install): **[ALMA Hub](https://github.com/Slenderman0039/ALMA)**

## A look at the app

<table>
<tr>
<td width="50%"><img src="docs/screenshots/02_startup.png" alt="Startup"><br><sub><b>Startup</b> — the app opens only when the whole platform is ready, with real loading progress.</sub></td>
<td width="50%"><img src="docs/screenshots/03_upload.png" alt="Upload"><br><sub><b>One gesture</b> — drop an EDF file, a PDF, an image or a phone photo: the full analysis starts by itself.</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/screenshots/04_analysis.png" alt="Analysis"><br><sub><b>Analysis</b> — live progress for each of the five tools.</sub></td>
<td width="50%"><img src="docs/screenshots/05_assessment.png" alt="Assessment"><br><sub><b>Assessment</b> — real model output on a held-out vEpiSet test page with generalized discharges (the EEG trace is not shown).</sub></td>
</tr>
</table>

## What it assesses

| Tool | Question | Input used |
|---|---|---|
| Epileptiform discharges | Spikes / sharp waves present? | image model + signal detector (EDF) |
| Location *(experimental)* | Frontal, temporal, centro-parietal, occipital, generalized | image model + topographic features (EDF) |
| Ongoing seizure | Electrographic seizure in 10-s segments? | image model + signal model (EDF) |
| Normal / abnormal | Whole-recording judgement | signal models (EDF) |
| Critical-care patterns *(experimental)* | Seizure, LPD, GPD, LRDA, GRDA, other | signal models (EDF) |

Main result — spike detection, 9-fold patient-wise cross-validation on all 84 vEpiSet patients: balanced accuracy
0.866, AUROC 0.936, AUPRC 0.804 (image model fused with our signal detector). External test (Aarhus, Dryad): detector
AUROC 0.915. Full results, limitations and the honest comparison with published work are in the
[model card](https://huggingface.co/alemc/ALMA-EEG).

## Repository layout

| Path | Content |
|---|---|
| `app/` | the desktop app (FastAPI + pywebview UI, `eegassist` package), `pyproject.toml` and locked `uv.lock` |
| `*.py` (root) | model code used by the app: EEG rendering, signal networks, feature extraction |
| `release/` | release tooling: module packaging (`make_release.py`), data guard, legal files, module media |
| `docs/` | banner and screenshots |

### Run without the launcher

Requirements: Windows or Linux, Python 3.12 via [uv](https://github.com/astral-sh/uv), NVIDIA GPU with ≥ 6 GB recommended.

```
cd app
uv sync --frozen
uv run python -m eegassist.fetch      # downloads ALMA-EEG weights and the base model (~10 GB)
uv run python -m eegassist.main
```

Tests: `uv run pytest` in `app/` (tests that need private development data are skipped automatically).

## Privacy and security

Everything runs on the local computer; no file is uploaded anywhere. Model files are pinned by sha256; pickled model
files are loaded only if their fingerprint matches the published one; PyTorch weights are loaded with
`weights_only=True`. Dependencies are pinned in `uv.lock` (0 known vulnerabilities at release time, Trivy).

## Credits and licenses

- **Alessandro Macaluso** — author: development, training, evaluation.
- **Asia Macaluso** — collaborator: original idea of the model.
- Code: Apache License 2.0 (`LICENSE`). Trained weights: CC BY-NC 4.0 (non-commercial).
- Base model Qwen3-VL-4B-Instruct (Qwen Team, Alibaba Cloud), Apache 2.0, downloaded from its original repository.
- Training and evaluation datasets, fonts, icons and third-party software are credited in `NOTICE.md`.
  No patient data is distributed.

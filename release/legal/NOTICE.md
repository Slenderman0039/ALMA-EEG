# ALMA-EEG — Notice, credits and third-party licenses

ALMA-EEG is a **research tool, not a medical device**. It is not cleared or approved by any regulator (EU MDR, FDA or
others). It must not be used to diagnose, treat or rule out any condition. Every output must be reviewed by a qualified
clinical neurophysiologist.

## Authors

- **Alessandro Macaluso** — author, development, training, evaluation; publisher.
- **Asia Macaluso** — collaborator; original idea of the model.

## Licenses of this release

- Application and launcher source code: Apache License 2.0 (see `LICENSE`).
- Trained weights (LoRA adapters and signal models): Creative Commons Attribution-NonCommercial 4.0 (CC BY-NC 4.0),
  because one training dataset (HMS) is licensed CC BY-NC 4.0.
- No patient data, EEG recordings, images, photos or videos are distributed with this release.

## Base model

- **Qwen3-VL-4B-Instruct** — Qwen Team, Alibaba Cloud. Apache License 2.0. Downloaded separately from its original
  repository; ALMA-EEG distributes only LoRA adapters trained on top of it (modification: parameter-efficient fine-tuning).

## Training data (credited; not redistributed)

| Dataset | License | Use |
|---|---|---|
| vEpiSet | CC BY 4.0 | spike detection and location |
| NMT Scalp EEG Dataset | CC BY 4.0 | normal/abnormal |
| NMT-Events | CC BY 4.0 | additional spike examples |
| CHB-MIT Scalp EEG Database (PhysioNet) | ODC-BY 1.0 | seizures |
| Siena Scalp EEG Database (PhysioNet) | CC BY 4.0 | seizures |
| HMS – Harmful Brain Activity Classification | CC BY-NC 4.0 | critical-care patterns |

## Evaluation data (credited; not redistributed, not used for training)

| Dataset | License |
|---|---|
| Kural et al. 2020, Dryad (Aarhus) | CC0 1.0 |
| Pediatric routine EEG, Mendeley Data | CC BY 4.0 |
| AES EEG atlas figures | CC BY-NC-SA 4.0 |

Full bibliographic citations of every dataset and paper are listed in the model card (`README.md` on Hugging Face).

## Software and assets included in the application

- **Figtree** font — The Figtree Project Authors, SIL Open Font License 1.1 (`app/web/assets/fonts/OFL.txt`).
- **Lucide** icons — Lucide Icons and Contributors, ISC License (`app/web/assets/icons/LICENSE`).
- **DejaVu Sans** font — Bitstream Vera license / public domain changes (`DejaVu-LICENSE.txt`).
- Python dependencies are installed from their original sources at install time (PyPI, PyTorch index) under their own
  licenses; the exact versions are pinned in `app/uv.lock`.

## Models used during development only (not distributed)

- **EEG-DINO** — X. Wang, X. Liu, X. Liu, Q. Si, Z. Xu, Y. Li, X. Zhen. *EEG-DINO: Learning EEG Foundation Models via
  Hierarchical Self-Distillation.* MICCAI 2025, LNCS 15960, pp. 196–205, doi:10.1007/978-3-032-04927-8_19. Weights:
  huggingface.co/eegdino/EEG-DINO. A development spike detector fine-tuned from EEG-DINO provided soft targets
  (knowledge distillation, weight 0.3) when training the development image model from which the released image adapter
  derives. No EEG-DINO weights are distributed with ALMA-EEG.
- **EEG-IED-Detection** (SenuaLab, MIT License) — model-definition code used during development to build the EEG-DINO
  based detector. Not distributed.

## Comparison with published work

Reference results quoted for comparison: Zhou et al., "Recasting Vision-Language Models as EEG Foundation Models for
Clinical Neurodiagnostics", arXiv:2611.05538. Their split is not public, so the comparison is not direct.

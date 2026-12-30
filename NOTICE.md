# ALMA-EEG — Notice, credits and third-party licenses

ALMA-EEG is a **research tool, not a medical device**. It is not cleared or approved by any regulator (EU MDR, FDA or
others). It must not be used to diagnose, treat or rule out any condition. Results have no medical or legal value, may be wrong and must not be used for clinical decisions.

## Authors

- **Alessandro Macaluso** — author, development, training, evaluation; publisher.

## Licenses of this release

- ALMA-EEG application: Apache License 2.0 (see `LICENSE`).
- Trained weights (LoRA adapters and signal models): Creative Commons Attribution-NonCommercial 4.0 (CC BY-NC 4.0),
  because one training dataset (HMS) is licensed CC BY-NC 4.0.
- No patient data, EEG recordings, images, photos or videos are distributed with this release.

## Base model

- **Qwen3-VL-4B-Instruct** — Qwen Team, Alibaba Cloud. Apache License 2.0. Downloaded separately from its original
  repository; ALMA-EEG distributes only LoRA adapters trained on top of it (modification: parameter-efficient fine-tuning).

## Pretrained weights used as a starting point

- **EfficientNet-B0, ImageNet weights** (`IMAGENET1K_V1`, torchvision, BSD 3-Clause; M. Tan, Q. V. Le, *EfficientNet:
  Rethinking Model Scaling for Convolutional Neural Networks*, ICML 2019, arXiv:1905.11946) — starting point of the
  spectrogram branch of the critical-care tool. The released file contains the weights after our training. ImageNet
  itself is not used or redistributed.

- **ResNet-18, ImageNet weights** (`IMAGENET1K_V1`, torchvision, BSD 3-Clause; K. He, X. Zhang, S. Ren, J. Sun, *Deep Residual Learning for
  Image Recognition*, CVPR 2016, arXiv:1512.03385) — starting point of the network that finds the traces in a page or a photo. The released
  file contains the weights after our training. ImageNet itself is not used or redistributed.

- **LaBraM at Scale, Quark-L** — J.-Y. Pan et al., *LaBraM at Scale: Scaling Data and Models for EEG Pretraining*,
  arXiv:2611.03165. MIT License, Copyright (c) 2026 LaBraM at Scale contributors (`LICENSE-LaBraM.txt`). Starting point of
  one of the two spike detectors on the signal. According to its authors, the encoder was pretrained mainly on the Temple University
  Hospital EEG Corpus (I. Obeid, J. Picone, *Frontiers in Neuroscience*, 2016, doi:10.3389/fnins.2016.00196). The released files contain the encoder weights after our training; the
  inference code in `eeg_labram.py` is adapted from the original repository.

## Training data (credited; not redistributed)

| Dataset | License | Use |
|---|---|---|
| vEpiSet | CC BY 4.0 | spike detection and location |
| NMT Scalp EEG Dataset | CC BY 4.0 | normal/abnormal |
| NMT-Events | CC BY 4.0 | additional spike examples |
| CHB-MIT Scalp EEG Database (PhysioNet) | ODC-BY 1.0 | seizures |
| Siena Scalp EEG Database (PhysioNet) | CC BY 4.0 | seizures |
| CHSZ, EEG-Based Epileptic Seizure Detection Dataset (Zenodo, doi:10.5281/zenodo.19333249) | CC BY 4.0 | seizures in children |
| EEG figures from open-access articles (PubMed Central) | CC BY | spike examples on real printed pages; every article is listed in `CREDITS_PMC.md` |
| M. S. Islam, S. Macdonald, M. Khamis, J. Williamson, Images of on-screen content with and without moire patterns (Zenodo, doi:10.5281/zenodo.15353789) | CC BY 4.0 | moiré patterns, cropped and rescaled, in the simulated photos used to train the networks that read the traces |
| HMS – Harmful Brain Activity Classification (Kaggle) | CC BY-NC 4.0; competition use and non-commercial and academic research | critical-care patterns |

HMS labels: we thank the experts of the Critical Care EEG Monitoring Research Consortium (CCEMRC), who labelled the data, and the institutions listed in the acknowledgements of the competition.

## Evaluation data (credited; not redistributed, not used for training)

| Dataset | License |
|---|---|
| Kural et al. 2020, Dryad (Aarhus) | CC0 1.0 |
| AES EEG atlas figures | CC BY-NC-SA 4.0 |
| EEG figures from open-access articles (PubMed Central), 126 figures used to choose the model and its page threshold | CC BY; listed in `CREDITS_PMC.md` |
| Shafiei et al. 2023, EEG and eye-gaze datasets for robot-assisted surgery performance evaluation, PhysioNet (doi:10.13026/qj5m-n649) | CC BY-NC-SA 4.0 |

Full bibliographic citations of every dataset and paper are listed in the model card (`README.md` on Hugging Face).

## Software and assets included in the application

- **Figtree** font — The Figtree Project Authors, SIL Open Font License 1.1 (`app/web/assets/fonts/OFL.txt`).
- **Lucide** icons — Lucide Icons and Contributors, ISC License (`app/web/assets/icons/LICENSE`).
- **DejaVu Sans** font — Bitstream Vera license / public domain changes (`DejaVu-LICENSE.txt`).
- PDF pages are opened with **pypdfium2** (Apache-2.0 / BSD-3-Clause) and **PDFium** (BSD-3-Clause).
- On Windows, the Microsoft Visual C++ runtime libraries are installed from the PyPI package `msvc-runtime` (Microsoft license terms); they are not
  included in this release.
- Python dependencies are installed from their original sources at install time (PyPI, PyTorch index) under their own
  licenses; the exact versions are pinned in `app/uv.lock`.

## Related work

Zhou et al., "Recasting Vision-Language Models as EEG Foundation Models for
Clinical Neurodiagnostics", arXiv:2611.05538.

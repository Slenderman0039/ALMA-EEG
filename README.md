<p align="center"><img src="docs/alma-eeg-banner.png" alt="ALMA-EEG" width="720"></p>

# ALMA-EEG

ALMA-EEG reads a routine scalp EEG — an EDF/BDF file, a rendered page (PNG/PDF) or a photo of the screen taken with a
phone — and reports five findings, each with a probability, a three-level verdict (positive / uncertain / negative) and
the reliability measured on patients never seen in training.

> **Research use only. Not a medical device.** ALMA-EEG is not cleared or approved by any regulator (EU MDR, FDA or
> others) and must not be used to diagnose, treat or rule out any condition. Results have no medical or legal value, may be wrong and must
> not be used for clinical decisions.

**Author:** Alessandro Macaluso · **Preprint:** [doi:10.5281/zenodo.25804078](https://doi.org/10.5281/zenodo.25804078)

- Model weights and model card: **[huggingface.co/alessandromacaluso/ALMA-EEG](https://huggingface.co/alessandromacaluso/ALMA-EEG)**
- Install and run it with the desktop launcher: **[ALMA Hub](https://github.com/Slenderman0039/ALMA/releases)**

## A look at the app

<table>
<tr>
<td width="50%"><img src="docs/screenshots/02_startup.png" alt="Startup"><br><sub><b>Startup</b> — the app opens only when the whole platform is ready, with real loading progress.</sub></td>
<td width="50%"><img src="docs/screenshots/03_upload.png" alt="Upload"><br><sub><b>Upload</b> — drop an EDF file, a PDF, an image or a phone photo, check it and start the full analysis.</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/screenshots/04_analysis.png" alt="Analysis"><br><sub><b>Analysis</b> — live progress for each of the five tools.</sub></td>
<td width="50%"><img src="docs/screenshots/05_assessment.png" alt="Assessment"><br><sub><b>Assessment</b> — real model output on a held-out vEpiSet test page annotated with generalized discharges (the EEG trace is not shown): the spike verdict is correct, the location (frontal) is not.</sub></td>
</tr>
<tr>
<td colspan="2"><img src="docs/screenshots/06_report.png" alt="Report"><br><sub><b>Report</b> — the results of the same page as a document, for research only. It has no medical or legal value.</sub></td>
</tr>
</table>

## What it assesses

| Tool | Question | Input used |
|---|---|---|
| Epileptiform discharges | Spikes / sharp waves present? | image model + signal detector (EDF, or signal recovered from the image) |
| Location *(experimental)* | Frontal, temporal, centro-parietal, occipital, generalized | topographic features of the signal (EDF); image model for pages and photos |
| Ongoing seizure | Electrographic seizure in 10-s segments? | image model + signal model (EDF, or signal recovered from the image) |
| Normal / abnormal *(experimental)* | Whole-recording judgement | signal models (EDF) |
| Critical-care patterns *(experimental)* | Seizure, LPD, GPD, LRDA, GRDA, other | signal models (EDF) |

From an image or a photo in the double-banana montage, version 1.3.0 also recovers the signal by following the traces, and uses it if an automatic check is passed; otherwise the image model works alone. Seizure and normal/abnormal then need a page of at least 10
seconds, and critical-care patterns are not assessed.

On 119 real photos of a monitor (12 patients, an easy group) this raised the AUROC from 0.949 to 0.980; on 550 video frames of 12 difficult patients from 0.838 to 0.884.

**Correction to version 1.2.0.** The photo results published with 1.2.0 were wrong. The page number shown in each photo had been read
automatically, and for 38 of 124 photos the wrong page was assigned, which gave 15 wrong labels. We identified the pages again by comparing every photo
with all 100 pages. With the right labels the same image model has AUROC 0.948, not 0.821. Version 1.2.0 also had a software error: the overall
verdict of a photo used the threshold of digital pages, so only 21% of photos with discharges were reported as "positive". Both are fixed in 1.3.0.

Main result — spike detection on EDF files, patient-wise cross-validation on vEpiSet (7 of 9 folds, 61 patients): balanced accuracy
0.862, AUROC 0.936, AUPRC 0.815 (image model fused with the signal detectors). Signal detectors alone on a dataset not used
for training (Aarhus, Dryad, 100 patients): AUROC 0.921. The cross-validated image models are sister models of the released one; the
model card explains the difference. Full results, known sources of optimism, and limitations are in the
[model card](https://huggingface.co/alessandromacaluso/ALMA-EEG).

## Benchmarks

<p align="center"><img src="docs/benchmarks/benchmark_auroc.png" alt="AUROC of ALMA-EEG by task and type of input" width="860"></p>
<p align="center"><img src="docs/benchmarks/benchmark_recall.png" alt="Recall by discharge type, critical-care pattern and location" width="860"></p>
<p align="center"><img src="docs/benchmarks/benchmark_folds.png" alt="AUROC and AUPRC of each cross-validation fold" width="760"></p>

Methods, tables and limits: [preprint (PDF)](docs/ALMA-EEG_preprint.pdf), [doi:10.5281/zenodo.25804078](https://doi.org/10.5281/zenodo.25804078), and [model card](https://huggingface.co/alessandromacaluso/ALMA-EEG).

## Why ALMA-EEG

The goal was to build a freely available tool that adds something to what already exists, through computer vision: analysing the EEG
as an image, the way it appears on a screen, in a PDF or in a photo. It is a small contribution that builds on public
datasets, open models and the work of many other people. It does not aim to replace existing tools.

## What it does

- Reads a routine scalp EEG as an EDF/BDF file, a PDF, an image or a phone photo of the screen.
- Answers five fixed questions: epileptiform discharges, their location, ongoing seizure, normal or abnormal recording,
  critical-care patterns.
- Gives a probability for each finding and says "uncertain" when the score is close to the threshold.
- Says "not assessed" when the input is not enough for a question, for example a page that is too short.
- With an EDF file, combines the image model with models that read the raw signal, and shows the detail of each time window.
- Runs on your own computer, with a desktop app and an HTTP API for other software.

## What it does not do

- It does not diagnose epilepsy or any other condition, and it does not rule them out. A negative result does not mean
  that the EEG is normal.
- It does not replace the neurophysiologist: about one in six windows with discharges is missed, and in our test data more than half of
  the flagged windows contain none.
- It does not reliably find centro-parietal discharges (recall 0.30).
- It does not predict future seizures, name the type of epilepsy or suggest a treatment.
- It is not a bedside monitor or an alarm.
- It is not tested on newborns or on intracranial EEG. Pages in a common-average montage are read less well than bipolar ones.
- It does not write free-text reports; the PDF report is a fixed template filled with the results.
- We do not claim that it is better than other published models.

## Future work

I plan to keep developing the model, with the main focus on computer vision: reading the EEG as an image, on a page, on a
screen or in a photo. The first targets are the weak points already known, such as centro-parietal
discharges and pages in other montages. This is a direction of work, not a promise of results.

## Requirements

| | |
|---|---|
| Operating system | Windows 10/11, 64-bit, or macOS 14 or later on Apple silicon (tested on macOS 26.6 with an M1) |
| Graphics card | On Windows, NVIDIA with 6 GB of memory or more recommended. Without one it runs on the processor, more slowly: a page takes a few minutes, a long EDF file can take hours |
| Memory | 16 GB |
| Free disk space | 18 GB |
| Download | about 10.5 GB of model files at first install, plus the Python packages; then it works offline |
| Software | none: ALMA Hub installs everything that is needed |

**With or without a graphics card.** The application adapts to the computer. It was run on a Windows PC with an NVIDIA RTX 2070 SUPER (8 GB) and,
on the processor alone, on the same PC and on a MacBook Pro M1 with 16 GB of memory. ALMA Hub is available for Windows and for Macs with Apple silicon; on a Mac the installed application uses the graphics processor of the Apple chip.

## Download and use

1. Download **[ALMA Hub](https://github.com/Slenderman0039/ALMA/releases)** and install it.
2. Choose ALMA-EEG: the launcher downloads the model from [Hugging Face](https://huggingface.co/alessandromacaluso/ALMA-EEG),
   verifies every file and starts the app.

This repository holds the documentation. The model files are on Hugging Face; no source code is released.

**From your own software.** The installed application can also run as a local HTTP API, without a window:

```
curl -H "Authorization: Bearer $ALMA_API_KEY" -F file=@recording.edf http://127.0.0.1:8765/v1/analyze
```

The result is JSON: a verdict and a probability for every tool, plus the detail of each time window. See
[`docs/API.md`](docs/API.md).

## Privacy and security

Everything runs on the local computer; no file is uploaded anywhere. The HTTP API is off by default, always needs a key,
and answers only to the same computer unless you open it yourself. Model files are pinned by sha256; pickled model
files are loaded only if their fingerprint matches the published one; PyTorch weights are loaded with
`weights_only=True`. Dependencies are pinned to exact versions. Trivy, on
2026-12-30, reports one known issue of medium severity, in the image library pillow 13.0.0 (CVE-2026-137940, denial of service in
`ImageMath`). No fixed version exists yet; ALMA-EEG does not use that function.

## How to cite

```bibtex
@misc{macaluso2026almaeeg,
  author    = {Macaluso, Alessandro},
  title     = {ALMA-EEG: a LoRA-adapted vision-language model fused with signal detectors for interictal epileptiform discharge detection in routine scalp EEG},
  year      = {2026},
  publisher = {Zenodo},
  note      = {Preprint},
  doi       = {10.5281/zenodo.25804078},
  url       = {https://doi.org/10.5281/zenodo.25804078}
}
```

## Credits and licenses

- **Alessandro Macaluso** — author: development, training, evaluation.
- Application: Apache License 2.0 (`LICENSE`). Trained weights: CC BY-NC 4.0 (non-commercial).
- Base model Qwen3-VL-4B-Instruct (Qwen Team, Alibaba Cloud), Apache 2.0, downloaded from its original repository.
- LaBraM at Scale, Quark-L (J.-Y. Pan et al., arXiv:2611.03165), MIT License: starting point of one of the two spike detectors on the signal.
- Training and evaluation datasets, fonts, icons and third-party software are credited in `NOTICE.md`.
  No patient data is distributed.

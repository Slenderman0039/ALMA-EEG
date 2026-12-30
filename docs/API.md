# ALMA-EEG HTTP API

Use ALMA-EEG from any program: a script, a web service, a notebook. No desktop window is needed.

> **Research use only. Not a medical device.** Do not use the output to diagnose, treat or rule out any condition.
> Results have no medical or legal value, may be wrong and must not be used for clinical decisions.

## Start the server

Install ALMA-EEG with [ALMA Hub](https://github.com/Slenderman0039/ALMA/releases), then open PowerShell. The first line is the
default folder: change it if you chose another one in ALMA Hub.

```powershell
$M = "$env:LOCALAPPDATA\org.alma.hub\modules\alma-eeg"
$env:ALMA_EEG_WEIGHTS = "$M\weights"; $env:ALMA_BASE_MODEL = "$M\base"
$env:HF_HUB_OFFLINE = "1"; $env:PYTHONUTF8 = "1"
cd "$M\code\app"
& "$M\env\Scripts\python.exe" -m eegassist.main --api
```

The server prints its address and an API key valid for that session. To choose your own key (16 characters or more), set
the environment variable `ALMA_API_KEY` before starting. The model takes about a minute or more to load:
`GET /v1/health` answers `loading`, then `ok`.

## One call

```
curl -H "Authorization: Bearer $ALMA_API_KEY" \
     -F file=@recording.edf \
     http://127.0.0.1:8765/v1/analyze
```

For a page image, a PDF or a photo, also say how many seconds of EEG the page shows:

```
curl -H "Authorization: Bearer $ALMA_API_KEY" -F file=@page.png -F seconds=10 http://127.0.0.1:8765/v1/analyze
```

From Python:

```python
import os, requests

with open("recording.edf", "rb") as f:
    r = requests.post("http://127.0.0.1:8765/v1/analyze", files={"file": f}, data={"tools": "ied,sz"},
                      headers={"Authorization": f"Bearer {os.environ['ALMA_API_KEY']}"})
r.raise_for_status()
for finding in r.json()["findings"]:
    print(finding["tool"], finding["verdict"], finding["text"])
```

## Endpoints

| Method and path | Purpose |
|---|---|
| `GET /v1/health` | `loading`, `ok` or `error`. No key needed |
| `GET /v1/model` | Version, tools, measured reliability of each tool, disclaimer |
| `POST /v1/analyze` | Analyse one file |
| `GET /v1/jobs/{id}` | State, progress and result of an analysis |
| `GET /v1/jobs/{id}/report.pdf` | Report as PDF (`?lang=en` or `it`) |
| `DELETE /v1/jobs/{id}` | Cancel an analysis and forget its result |
| `GET /v1/openapi.json` | OpenAPI description, to generate clients. No key needed |

### Fields of `POST /v1/analyze` (multipart form)

| Field | Default | Meaning |
|---|---|---|
| `file` | required | EDF, BDF, PNG, JPEG, HEIC or PDF, up to 300 MB |
| `tools` | `full` | comma-separated list of `ied`, `loc`, `sz`, `abn`, `iiic` |
| `seconds` | `10` | images only: seconds of EEG shown on the page (1–60) |
| `page` | `0` | PDF only: page number, from 0 |
| `rotate` | `0` | images only: clockwise rotation, 0, 90, 180 or 270 |
| `crop` | none | images only: `[x0, y0, x1, y1]` as fractions of the image, 0–1 |
| `force` | `false` | images only: analyse even if the image checks fail (traces that look vertical, image that does not look like an EEG); the report says so |
| `use_signal` | `true` | EDF only: also use the signal models |
| `lang` | `en` | language of the text in `findings`, `en` or `it` |
| `wait` | `true` | `false` returns `202` and an `id` at once; then poll `/v1/jobs/{id}` |

Use `wait=false` for long recordings.

### Answer

| Key | Content |
|---|---|
| `id`, `state`, `stage`, `progress` | the job; `state` is `queued`, `running`, `done`, `error` or `cancelled` |
| `findings` | one entry per tool: `tool`, `label`, `text`, `verdict` (`positive`, `uncertain`, `negative` or `null`) |
| `result.tools.<tool>` | full detail: probability of every window, and merged events for EDF files |
| `result.not_assessed` | images only: tools that were not run, with the reason |
| `meta` | model, thresholds and version used, measured reliability, processing time |
| `error` | `null`, or `code` and `message` |
| `disclaimer` | keep it next to the result wherever you show it |

A tool answers only in conditions close to those it was measured in. `sz` and `abn` need at least 10 seconds of EEG, and
`iiic` needs an EDF file. Otherwise the tool is listed in `not_assessed` and its finding has `"not_assessed": true`:
this means "unknown", not "negative".

### Errors

| Status | When |
|---|---|
| 400 | unreadable file, wrong parameter, vertical traces (use `rotate`) |
| 401 | missing or wrong key |
| 403 | host name not allowed (see below) |
| 404 | unknown job |
| 413 | file too large |
| 422 | the image does not look like an EEG |
| 503 | the model is still loading |

On an NVIDIA RTX 2070 SUPER one page image took about 2 seconds and a 4-minute EDF file 39 seconds.

Files are analysed one at a time; other requests wait their turn. The server keeps the last 20 results in memory.

## Use from other computers

By default the server answers only to the computer it runs on. To open it to your network you must choose a key and name
the address that clients will use:

```powershell
$env:ALMA_API_KEY = "..."
& "$M\env\Scripts\python.exe" -m eegassist.main --api --host 0.0.0.0 --port 8765 --allow-host 192.168.1.20
```

The server speaks plain HTTP. EEG files are health data: outside a trusted network, put it behind a reverse proxy with
HTTPS, and follow the data-protection rules that apply to you. Do not expose it directly to the Internet.

## License

The application is Apache-2.0. The trained weights are **CC BY-NC 4.0**: non-commercial use, with attribution. This also
applies to services built on this API. See [`NOTICE.md`](../NOTICE.md) for the datasets and software to credit.

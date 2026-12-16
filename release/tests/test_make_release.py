import json
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import make_release as MR  # noqa: E402

EEG = Path(__file__).resolve().parents[3] / "eeg"


def test_check_no_data_rejects_data_files():
    for bad in ("x/rec.edf", "a/b.CSV", "foto.jpg", "v.mp4", "X.npy", "t.parquet"):
        with pytest.raises(ValueError):
            MR.check_no_data([bad])
    MR.check_no_data(["a/model.pt", "web/assets/icons/x.svg", "app/eegassist/api.py"])
    MR.check_no_data(["app/web/assets/brand/alma-eeg-lockup-dark.png"])          # marchio: ammesso
    for bad in ("app/web/assets/brand/altro.png", "app/web/assets/x.png", "app/web/assets/brand/foto.jpg"):
        with pytest.raises(ValueError):
            MR.check_no_data([bad])


def test_clean_models_drops_local_paths_and_unreleased():
    reg = {"models": [{"id": "alma-eeg", "adapter_dir": "D:/x", "hf_subdir": "adapters/alma-eeg"},
                      {"id": "pilot-strong", "adapter_dir": "D:/y"}]}
    out = MR.clean_models(reg)
    assert out["models"] == [{"id": "alma-eeg", "hf_subdir": "adapters/alma-eeg"}]


def test_clean_thresholds_keeps_only_used_keys():
    th = {"ied_fused": {"threshold": 0.3}, "ied_fused_v3a": {}, "sig_bundle": "D:\\EEG-work", "version": "x"}
    assert MR.clean_thresholds(th) == {"ied_fused": {"threshold": 0.3}, "version": "x"}


def test_code_members_have_no_data_and_no_dev_paths():
    m = MR.code_members(EEG)
    names = set(m)
    assert "app/eegassist/main.py" in names and "analyze_eeg.py" in names and "app/uv.lock" in names
    assert not any(n.startswith("app/tests") for n in names)
    assert "analyze_legacy.py" not in names and "sparcnet.py" not in names
    for n in ("app/eegassist/models.json", "app/eegassist/thresholds.json"):
        assert b"D:/EEG-work" not in m[n] and b"D:\\\\EEG-work" not in m[n]


def test_code_zip_is_reproducible(tmp_path):
    a = MR.build_code_zip(EEG, tmp_path / "a.zip")
    b = MR.build_code_zip(EEG, tmp_path / "b.zip")
    assert a["sha256"] == b["sha256"]
    with zipfile.ZipFile(tmp_path / "a.zip") as z:
        assert all(".." not in n and not n.startswith("/") for n in z.namelist())


def test_manifest_credits():
    m = MR.manifest({"path": "c.zip", "sha256": "0", "size": 1}, [], "https://example.org")
    assert m["authors"] == ["Alessandro Macaluso"] and "Asia Macaluso" in m["credits"][0]
    assert m["license"]["weights"] == "CC-BY-NC-4.0" and m["medical_disclaimer"] is True
    json.dumps(m)

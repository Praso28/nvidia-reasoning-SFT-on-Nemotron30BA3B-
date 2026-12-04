"""Checks on the submission packer. These run without torch or a GPU."""
import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pack_submission = _load("pack_submission")

GOOD = {
    "r": 32,
    "lora_alpha": 64,
    "base_model_name_or_path": None,
    "inference_mode": False,
    "target_modules": ["in_proj", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "lm_head"],
}


def _write(tmp_path, cfg):
    (tmp_path / "adapter_config.json").write_text(json.dumps(cfg))
    (tmp_path / "adapter_model.safetensors").write_bytes(b"\0" * 16)
    return tmp_path


def test_good_config_passes(tmp_path):
    assert pack_submission.validate_config(_write(tmp_path, GOOD) / "adapter_config.json") == []


@pytest.mark.parametrize(
    "change, fragment",
    [
        ({"r": 64}, "r=64"),
        ({"target_modules": "all-linear"}, "must be a list"),
        ({"target_modules": [m for m in GOOD["target_modules"] if m != "up_proj"]}, "up_proj"),
        ({"base_model_name_or_path": "nvidia/x"}, "WARNING"),
    ],
)
def test_bad_configs_are_flagged(tmp_path, change, fragment):
    errors = pack_submission.validate_config(_write(tmp_path, {**GOOD, **change}) / "adapter_config.json")
    assert any(fragment in e for e in errors), errors


def test_pack_writes_both_files(tmp_path):
    (tmp_path / "in").mkdir()
    src = _write(tmp_path / "in", GOOD)
    out = tmp_path / "submission.zip"
    pack_submission.pack(src, out)
    with zipfile.ZipFile(out) as zf:
        assert sorted(zf.namelist()) == ["adapter_config.json", "adapter_model.safetensors"]


def test_pack_refuses_bad_config(tmp_path):
    (tmp_path / "in").mkdir()
    src = _write(tmp_path / "in", {**GOOD, "r": 8})
    with pytest.raises(SystemExit):
        pack_submission.pack(src, tmp_path / "submission.zip")


def test_adapter_key_rename():
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    convert = _load("convert_adapter")
    assert convert._rename("base_model.model.model.layers.0.mixer.in_proj.lora_A.weight") == (
        "base_model.model.backbone.layers.0.mixer.in_proj.lora_A.weight"
    )
    assert convert._rename("base_model.model.model.lm_head.lora_B.weight") == "base_model.model.lm_head.lora_B.weight"


def test_notebook_is_in_sync_with_its_builder(tmp_path):
    """kaggle/notebook.ipynb must be exactly what kaggle/build_notebook.py writes."""
    import runpy
    import shutil

    shutil.copy(ROOT / "kaggle" / "build_notebook.py", tmp_path / "build_notebook.py")
    runpy.run_path(str(tmp_path / "build_notebook.py"), run_name="__main__")
    built = json.loads((tmp_path / "notebook.ipynb").read_text(encoding="utf-8"))
    committed = json.loads((ROOT / "kaggle" / "notebook.ipynb").read_text(encoding="utf-8"))
    assert built == committed

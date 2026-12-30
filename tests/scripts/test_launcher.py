"""Tests for CUDA-detection, wheel-URL, and DB helpers in scripts/launcher.py."""

from __future__ import annotations

import importlib.util
import json
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

_LAUNCHER_PATH = Path(__file__).resolve().parents[2] / "scripts" / "launcher.py"
_spec = importlib.util.spec_from_file_location("launcher", _LAUNCHER_PATH)
assert _spec is not None and _spec.loader is not None
launcher = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launcher)  # type: ignore[union-attr]


def _make_smi_result(stdout: str, returncode: int = 0) -> MagicMock:
    return MagicMock(returncode=returncode, stdout=stdout)


class _FakeCudaLib:
    def __init__(
        self, *, init_rc: int = 0, device_count: int = 1, driver_version: int = 13050
    ) -> None:
        self._init_rc, self._device_count, self._driver_version = (
            init_rc,
            device_count,
            driver_version,
        )

    def cuInit(self, _flags: int) -> int:
        return self._init_rc

    def cuDeviceGetCount(self, out_ptr: object) -> int:
        out_ptr._obj.value = self._device_count  # type: ignore[attr-defined]
        return 0

    def cuDriverGetVersion(self, out_ptr: object) -> int:
        out_ptr._obj.value = self._driver_version  # type: ignore[attr-defined]
        return 0


# ── CUDA version detection ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("cdll_kwargs", "expected"),
    [
        ({"return_value": _FakeCudaLib(device_count=1, driver_version=13050)}, (13, 5)),
        ({"side_effect": OSError("not found")}, None),
        ({"return_value": _FakeCudaLib(device_count=0, driver_version=13050)}, None),
        ({"return_value": _FakeCudaLib(init_rc=100)}, None),
    ],
)
def test_detect_cuda_version_from_driver(
    cdll_kwargs: dict[str, object], expected: tuple[int, int] | None
) -> None:
    with (
        patch.object(launcher.sys, "platform", "linux"),
        patch.object(launcher.ctypes, "CDLL", **cdll_kwargs),
    ):
        assert launcher._detect_cuda_version_from_driver() == expected


_SMI_XML_OK = (
    '<?xml version="1.0" ?><nvidia_smi_log><driver_version>621.47</driver_version>'
    "<cuda_version>13.5</cuda_version><attached_gpus>1</attached_gpus></nvidia_smi_log>"
)
_SMI_XML_ZERO = "<nvidia_smi_log><cuda_version>13.5</cuda_version><attached_gpus>0</attached_gpus></nvidia_smi_log>"


@pytest.mark.parametrize(
    ("run_kwargs", "expected"),
    [
        ({"return_value": _make_smi_result(_SMI_XML_OK)}, (13, 5)),
        ({"return_value": _make_smi_result(_SMI_XML_ZERO)}, None),
        ({"side_effect": FileNotFoundError}, None),
        ({"return_value": _make_smi_result("", returncode=1)}, None),
        ({"return_value": _make_smi_result("not xml")}, None),
    ],
)
def test_detect_cuda_version_from_nvidia_smi(
    run_kwargs: dict[str, object], expected: tuple[int, int] | None
) -> None:
    with patch("subprocess.run", **run_kwargs) as mock_run:
        assert launcher._detect_cuda_version_from_nvidia_smi() == expected
    assert mock_run.call_args.args[0] == ["nvidia-smi", "-q", "-x"]


def test_detect_cuda_version_prefers_driver_and_falls_back_to_smi() -> None:
    with (
        patch.object(launcher, "_detect_cuda_version_from_driver", return_value=(13, 5)),
        patch.object(launcher, "_detect_cuda_version_from_nvidia_smi") as mock_smi,
    ):
        assert launcher._detect_cuda_version() == (13, 5)
    mock_smi.assert_not_called()

    with (
        patch.object(launcher, "_detect_cuda_version_from_driver", return_value=None),
        patch.object(launcher, "_detect_cuda_version_from_nvidia_smi", return_value=(12, 8)),
    ):
        assert launcher._detect_cuda_version() == (12, 8)


# ── _cuda_to_whl_url ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ((12, 1), "https://download.pytorch.org/whl/cu121"),
        ((12, 4), "https://download.pytorch.org/whl/cu124"),
        ((12, 6), "https://download.pytorch.org/whl/cu126"),
        ((12, 8), "https://download.pytorch.org/whl/cu128"),
        ((13, 0), "https://download.pytorch.org/whl/cu130"),
        ((12, 3), "https://download.pytorch.org/whl/cu121"),
        ((12, 5), "https://download.pytorch.org/whl/cu124"),
        ((14, 0), "https://download.pytorch.org/whl/cu130"),
        ((12, 0), None),
        ((11, 8), None),
    ],
)
def test_cuda_to_whl_url(version: tuple[int, int], expected: str | None) -> None:
    assert launcher._cuda_to_whl_url(version) == expected


# ── _get_db_path ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("config_spec", "expect_db"),
    [
        (None, False),
        ({}, False),
        ("not-valid-json", False),
        ({"photos_root": "photos"}, False),
        ({"photos_root": "photos", "db_root": "state"}, True),
    ],
)
def test_get_db_path_from_repo_config(
    tmp_path: Path, config_spec: dict[str, str] | str | None, expect_db: bool
) -> None:
    db_root = tmp_path / "state"
    if isinstance(config_spec, dict):
        payload = {k: str(tmp_path / v) for k, v in config_spec.items()}
        (tmp_path / ".takeout-rater.json").write_text(json.dumps(payload), encoding="utf-8")
    elif isinstance(config_spec, str):
        (tmp_path / ".takeout-rater.json").write_text(config_spec, encoding="utf-8")

    with (
        patch.object(launcher, "ROOT", tmp_path),
        patch.object(launcher.Path, "home", return_value=tmp_path / "home"),
    ):
        result = launcher._get_db_path()

    assert result == (db_root / "takeout-rater" / "library.sqlite" if expect_db else None)


def test_get_db_path_uses_user_local_config(tmp_path: Path) -> None:
    db_root = tmp_path / "state"
    app_dir = tmp_path / "home" / ".takeout_rater"
    app_dir.mkdir(parents=True)
    (app_dir / "config.json").write_text(json.dumps({"db_root": str(db_root)}), encoding="utf-8")

    with (
        patch.object(launcher, "ROOT", tmp_path / "repo"),
        patch.object(launcher.Path, "home", return_value=tmp_path / "home"),
    ):
        assert launcher._get_db_path() == db_root / "takeout-rater" / "library.sqlite"


# ── _prompt_and_delete_db & runtime helpers ──────────────────────────────────


@pytest.mark.parametrize(
    ("input_kwargs", "expect_deleted"),
    [
        ({"return_value": "y"}, True),
        ({"return_value": "yes"}, True),
        ({"return_value": "n"}, False),
        ({"return_value": ""}, False),
        ({"side_effect": EOFError}, False),
    ],
)
def test_prompt_and_delete_db(
    tmp_path: Path, input_kwargs: dict[str, object], expect_deleted: bool
) -> None:
    files = [
        tmp_path / "library.sqlite",
        tmp_path / "library.sqlite-wal",
        tmp_path / "library.sqlite-shm",
    ]
    for f in files:
        f.write_bytes(b"")

    with patch("builtins.input", **input_kwargs):
        result = launcher._prompt_and_delete_db(files[0])

    assert result is expect_deleted
    assert all(f.exists() is (not expect_deleted) for f in files)


def test_wait_for_server_returns_false_when_process_already_dead() -> None:
    dead_proc = MagicMock(poll=MagicMock(return_value=3))
    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("refused")):
        assert launcher._wait_for_server(dead_proc, timeout=5) is False


def test_read_installed_torch_cuda_parses_version_py(tmp_path: Path) -> None:
    version_py = tmp_path / "Lib" / "site-packages" / "torch" / "version.py"
    version_py.parent.mkdir(parents=True)
    version_py.write_text(
        "from typing import Optional\n__version__ = '2.11.0+cu130'\ncuda: Optional[str] = '13.0'\n",
        encoding="utf-8",
    )
    with patch.object(launcher, "VENV", tmp_path):
        assert launcher._read_installed_torch_cuda() == "13.0"

    version_py.write_text("cuda = None\n", encoding="utf-8")
    with patch.object(launcher, "VENV", tmp_path):
        assert launcher._read_installed_torch_cuda() is None


def test_print_gpu_diagnostics_reports_gpu_and_cpu_states(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with (
        patch.object(launcher, "_read_installed_torch_cuda", return_value="13.0"),
        patch.object(launcher, "_detect_gpu", return_value=("NVIDIA GeForce RTX 2080", (13, 5))),
    ):
        launcher._print_gpu_diagnostics()
    assert (
        "GPU: NVIDIA GeForce RTX 2080 (PyTorch CUDA 13.0, driver CUDA 13.5)"
        in capsys.readouterr().out
    )

    with (
        patch.object(launcher, "_read_installed_torch_cuda", return_value=None),
        patch.object(launcher, "_detect_gpu", return_value=("NVIDIA GeForce RTX 2080", (13, 5))),
    ):
        launcher._print_gpu_diagnostics()
    out_cpu = capsys.readouterr().out
    assert "running on CPU" in out_cpu and "CPU-only PyTorch" in out_cpu

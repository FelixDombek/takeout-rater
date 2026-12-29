"""Tests for CUDA-detection and wheel-URL helpers in scripts/launcher.py."""

from __future__ import annotations

import importlib.util
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

# ---------------------------------------------------------------------------
# Import the launcher module from scripts/ (not a package, so use spec)
# ---------------------------------------------------------------------------

_LAUNCHER_PATH = Path(__file__).resolve().parents[2] / "scripts" / "launcher.py"
_spec = importlib.util.spec_from_file_location("launcher", _LAUNCHER_PATH)
assert _spec is not None and _spec.loader is not None
launcher = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launcher)  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# _detect_cuda_version
# ---------------------------------------------------------------------------


def _make_smi_result(stdout: str, returncode: int = 0) -> MagicMock:
    r = MagicMock()
    r.returncode = returncode
    r.stdout = stdout
    return r


class _FakeCudaLib:
    def __init__(
        self,
        *,
        init_rc: int = 0,
        device_count: int = 1,
        count_rc: int = 0,
        driver_version: int = 13050,
        version_rc: int = 0,
    ) -> None:
        self._init_rc = init_rc
        self._device_count = device_count
        self._count_rc = count_rc
        self._driver_version = driver_version
        self._version_rc = version_rc

    def cuInit(self, _flags: int) -> int:
        return self._init_rc

    def cuDeviceGetCount(self, out_ptr: object) -> int:
        out_ptr._obj.value = self._device_count  # type: ignore[attr-defined]
        return self._count_rc

    def cuDriverGetVersion(self, out_ptr: object) -> int:
        out_ptr._obj.value = self._driver_version  # type: ignore[attr-defined]
        return self._version_rc


def test_detect_cuda_version_from_driver_parses_version() -> None:
    fake = _FakeCudaLib(device_count=1, driver_version=13050)
    with (
        patch.object(launcher.sys, "platform", "linux"),
        patch.object(launcher.ctypes, "CDLL", return_value=fake),
    ):
        assert launcher._detect_cuda_version_from_driver() == (13, 5)


def test_detect_cuda_version_from_driver_missing_library() -> None:
    with (
        patch.object(launcher.sys, "platform", "linux"),
        patch.object(launcher.ctypes, "CDLL", side_effect=OSError("not found")),
    ):
        assert launcher._detect_cuda_version_from_driver() is None


def test_detect_cuda_version_from_driver_no_gpus() -> None:
    fake = _FakeCudaLib(device_count=0, driver_version=13050)
    with (
        patch.object(launcher.sys, "platform", "linux"),
        patch.object(launcher.ctypes, "CDLL", return_value=fake),
    ):
        assert launcher._detect_cuda_version_from_driver() is None


def test_detect_cuda_version_from_driver_init_fails() -> None:
    fake = _FakeCudaLib(init_rc=100)
    with (
        patch.object(launcher.sys, "platform", "linux"),
        patch.object(launcher.ctypes, "CDLL", return_value=fake),
    ):
        assert launcher._detect_cuda_version_from_driver() is None


def test_detect_cuda_version_from_nvidia_smi_xml() -> None:
    xml_output = (
        '<?xml version="1.0" ?>\n'
        "<nvidia_smi_log>\n"
        "  <driver_version>621.47</driver_version>\n"
        "  <cuda_version>13.5</cuda_version>\n"
        "  <attached_gpus>1</attached_gpus>\n"
        "</nvidia_smi_log>\n"
    )
    with patch("subprocess.run", return_value=_make_smi_result(xml_output)) as mock_run:
        assert launcher._detect_cuda_version_from_nvidia_smi() == (13, 5)
    assert mock_run.call_args.args[0] == ["nvidia-smi", "-q", "-x"]


def test_detect_cuda_version_from_nvidia_smi_zero_gpus() -> None:
    xml_output = (
        "<nvidia_smi_log><cuda_version>13.5</cuda_version><attached_gpus>0</attached_gpus>"
        "</nvidia_smi_log>"
    )
    with patch("subprocess.run", return_value=_make_smi_result(xml_output)):
        assert launcher._detect_cuda_version_from_nvidia_smi() is None


def test_detect_cuda_version_from_nvidia_smi_not_found() -> None:
    with patch("subprocess.run", side_effect=FileNotFoundError):
        assert launcher._detect_cuda_version_from_nvidia_smi() is None


def test_detect_cuda_version_from_nvidia_smi_nonzero_returncode() -> None:
    with patch("subprocess.run", return_value=_make_smi_result("", returncode=1)):
        assert launcher._detect_cuda_version_from_nvidia_smi() is None


def test_detect_cuda_version_from_nvidia_smi_invalid_xml() -> None:
    with patch("subprocess.run", return_value=_make_smi_result("not xml")):
        assert launcher._detect_cuda_version_from_nvidia_smi() is None


def test_detect_cuda_version_prefers_driver_api_over_smi() -> None:
    with (
        patch.object(launcher, "_detect_cuda_version_from_driver", return_value=(13, 5)),
        patch.object(launcher, "_detect_cuda_version_from_nvidia_smi") as mock_smi,
    ):
        assert launcher._detect_cuda_version() == (13, 5)
    mock_smi.assert_not_called()


def test_detect_cuda_version_falls_back_to_smi_xml() -> None:
    with (
        patch.object(launcher, "_detect_cuda_version_from_driver", return_value=None),
        patch.object(launcher, "_detect_cuda_version_from_nvidia_smi", return_value=(12, 8)),
    ):
        assert launcher._detect_cuda_version() == (12, 8)


# ---------------------------------------------------------------------------
# _cuda_to_whl_url
# ---------------------------------------------------------------------------


def test_cuda_to_whl_url_exact_121() -> None:
    assert launcher._cuda_to_whl_url((12, 1)) == "https://download.pytorch.org/whl/cu121"


def test_cuda_to_whl_url_exact_124() -> None:
    assert launcher._cuda_to_whl_url((12, 4)) == "https://download.pytorch.org/whl/cu124"


def test_cuda_to_whl_url_exact_126() -> None:
    assert launcher._cuda_to_whl_url((12, 6)) == "https://download.pytorch.org/whl/cu126"


def test_cuda_to_whl_url_exact_128() -> None:
    assert launcher._cuda_to_whl_url((12, 8)) == "https://download.pytorch.org/whl/cu128"


def test_cuda_to_whl_url_exact_130() -> None:
    assert launcher._cuda_to_whl_url((13, 0)) == "https://download.pytorch.org/whl/cu130"


def test_cuda_to_whl_url_between_versions_uses_lower() -> None:
    # CUDA 12.3 → no exact match; falls through to cu121 (first entry >= 12.1)
    url = launcher._cuda_to_whl_url((12, 3))
    assert url == "https://download.pytorch.org/whl/cu121"


def test_cuda_to_whl_url_between_124_and_126() -> None:
    # CUDA 12.5 → no exact match; falls through to cu124
    url = launcher._cuda_to_whl_url((12, 5))
    assert url == "https://download.pytorch.org/whl/cu124"


def test_cuda_to_whl_url_future_version() -> None:
    # A hypothetical CUDA 14.0 should map to the newest known entry (cu130)
    url = launcher._cuda_to_whl_url((14, 0))
    assert url == "https://download.pytorch.org/whl/cu130"


def test_cuda_to_whl_url_too_old() -> None:
    assert launcher._cuda_to_whl_url((11, 8)) is None


def test_cuda_to_whl_url_exactly_at_minimum() -> None:
    assert launcher._cuda_to_whl_url((12, 1)) is not None


def test_cuda_to_whl_url_just_below_minimum() -> None:
    assert launcher._cuda_to_whl_url((12, 0)) is None


# ---------------------------------------------------------------------------
# _get_db_path
# ---------------------------------------------------------------------------


def test_get_db_path_returns_none_without_db_root(tmp_path: Path) -> None:
    photos_root = tmp_path / "my_photos"
    config = tmp_path / ".takeout-rater.json"
    import json

    config.write_text(json.dumps({"photos_root": str(photos_root)}), encoding="utf-8")

    with (
        patch.object(launcher, "ROOT", tmp_path),
        patch.object(launcher.Path, "home", return_value=tmp_path / "home"),
    ):
        result = launcher._get_db_path()

    assert result is None


def test_get_db_path_uses_db_root_when_present(tmp_path: Path) -> None:
    """db_root overrides photos_root for DB location."""
    photos = tmp_path / "photos"
    db_root = tmp_path / "state"
    config = tmp_path / ".takeout-rater.json"
    import json

    config.write_text(
        json.dumps({"photos_root": str(photos), "db_root": str(db_root)}),
        encoding="utf-8",
    )

    with (
        patch.object(launcher, "ROOT", tmp_path),
        patch.object(launcher.Path, "home", return_value=tmp_path / "home"),
    ):
        result = launcher._get_db_path()

    assert result == db_root / "takeout-rater" / "library.sqlite"


def test_get_db_path_returns_none_when_config_absent(tmp_path: Path) -> None:
    with (
        patch.object(launcher, "ROOT", tmp_path),
        patch.object(launcher.Path, "home", return_value=tmp_path / "home"),
    ):
        assert launcher._get_db_path() is None


def test_get_db_path_returns_none_when_config_has_no_paths(
    tmp_path: Path,
) -> None:
    config = tmp_path / ".takeout-rater.json"
    config.write_text("{}", encoding="utf-8")

    with (
        patch.object(launcher, "ROOT", tmp_path),
        patch.object(launcher.Path, "home", return_value=tmp_path / "home"),
    ):
        assert launcher._get_db_path() is None


def test_get_db_path_returns_none_on_malformed_json(tmp_path: Path) -> None:
    config = tmp_path / ".takeout-rater.json"
    config.write_text("not-valid-json", encoding="utf-8")

    with (
        patch.object(launcher, "ROOT", tmp_path),
        patch.object(launcher.Path, "home", return_value=tmp_path / "home"),
    ):
        assert launcher._get_db_path() is None


def test_get_db_path_uses_user_local_config(tmp_path: Path) -> None:
    db_root = tmp_path / "state"
    app_dir = tmp_path / "home" / ".takeout_rater"
    app_dir.mkdir(parents=True)
    config = app_dir / "config.json"
    import json

    config.write_text(json.dumps({"db_root": str(db_root)}), encoding="utf-8")

    with (
        patch.object(launcher, "ROOT", tmp_path / "repo"),
        patch.object(launcher.Path, "home", return_value=tmp_path / "home"),
    ):
        result = launcher._get_db_path()

    assert result == db_root / "takeout-rater" / "library.sqlite"


# ---------------------------------------------------------------------------
# _prompt_and_delete_db
# ---------------------------------------------------------------------------


def test_prompt_and_delete_db_yes_deletes_file(tmp_path: Path) -> None:
    db = tmp_path / "library.sqlite"
    db.write_bytes(b"")

    with patch("builtins.input", return_value="y"):
        result = launcher._prompt_and_delete_db(db)

    assert result is True
    assert not db.exists()


def test_prompt_and_delete_db_yes_removes_wal_shm(tmp_path: Path) -> None:
    db = tmp_path / "library.sqlite"
    wal = tmp_path / "library.sqlite-wal"
    shm = tmp_path / "library.sqlite-shm"
    for f in (db, wal, shm):
        f.write_bytes(b"")

    with patch("builtins.input", return_value="yes"):
        launcher._prompt_and_delete_db(db)

    assert not wal.exists()
    assert not shm.exists()


def test_prompt_and_delete_db_no_keeps_file(tmp_path: Path) -> None:
    db = tmp_path / "library.sqlite"
    db.write_bytes(b"")

    with patch("builtins.input", return_value="n"):
        result = launcher._prompt_and_delete_db(db)

    assert result is False
    assert db.exists()


def test_prompt_and_delete_db_empty_answer_keeps_file(tmp_path: Path) -> None:
    db = tmp_path / "library.sqlite"
    db.write_bytes(b"")

    with patch("builtins.input", return_value=""):
        result = launcher._prompt_and_delete_db(db)

    assert result is False
    assert db.exists()


def test_prompt_and_delete_db_eof_returns_false(tmp_path: Path) -> None:
    db = tmp_path / "library.sqlite"
    db.write_bytes(b"")

    with patch("builtins.input", side_effect=EOFError):
        result = launcher._prompt_and_delete_db(db)

    assert result is False


# ---------------------------------------------------------------------------
# _wait_for_server — dead-process bail-out
# ---------------------------------------------------------------------------


def test_wait_for_server_returns_false_when_process_already_dead() -> None:
    dead_proc = MagicMock()
    dead_proc.poll.return_value = 3  # process exited

    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("refused")):
        result = launcher._wait_for_server(dead_proc, timeout=5)

    assert result is False


# ---------------------------------------------------------------------------
# Launch step debug output
# ---------------------------------------------------------------------------


def test_main_prints_debug_lines_for_every_launch_step(tmp_path: Path, capsys: object) -> None:
    """main() emits concise single-line debug output without spawning a torch subprocess."""
    mock_proc = MagicMock()
    mock_proc.pid = 12345
    mock_proc.poll.return_value = None
    mock_proc.returncode = 0
    mock_proc.wait.return_value = 0

    with (
        patch.object(launcher, "ROOT", tmp_path),
        patch.object(launcher, "_python_ok", return_value=True),
        patch.object(launcher, "_check_install_status", return_value=(False, "up to date.")),
        patch.object(launcher, "_venv_python", return_value=tmp_path / "python"),
        patch.object(launcher, "_read_installed_torch_cuda", return_value=None),
        patch.object(launcher, "_detect_gpu", return_value=None),
        patch.object(launcher, "_wait_for_server", return_value=True),
        patch("subprocess.run") as mock_run,
        patch("subprocess.Popen", return_value=mock_proc) as mock_popen,
        patch("webbrowser.open"),
        patch("signal.signal"),
    ):
        launcher.main()

    full_out = capsys.readouterr().out  # type: ignore[attr-defined]

    # GPU diagnostics must not spawn a slow torch-importing subprocess.
    mock_run.assert_not_called()

    # Output has no "+Xs" timestamps and no "Step x/y:" prefixes.
    assert "[launcher +" not in full_out
    assert "Step " not in full_out
    assert "[launcher] Launcher started" in full_out
    assert "Checking Python version" in full_out
    assert "... OK (" in full_out
    assert "Checking virtual environment and dependencies" in full_out
    assert "... up to date." in full_out
    assert "Checking PyTorch GPU/CUDA availability" in full_out
    assert "GPU: none -- running on CPU" in full_out
    assert "Checking TensorRT library folder" in full_out
    assert "... not found." in full_out
    assert "Starting server on" in full_out
    assert "Opening browser" in full_out
    assert "... done." in full_out
    assert "Server running; waiting for process exit" in full_out

    # Server subprocess should be launched with -u for unbuffered output.
    spawned_cmd = mock_popen.call_args[0][0]
    assert "-u" in spawned_cmd


def test_read_installed_torch_cuda_parses_version_py(tmp_path: Path) -> None:
    """_read_installed_torch_cuda reads cuda version from torch/version.py via AST."""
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


def test_print_gpu_diagnostics_reports_gpu_and_cpu_states(capsys: object) -> None:
    """_print_gpu_diagnostics formats CUDA GPU, CPU-only torch, and no-GPU cleanly."""
    with (
        patch.object(launcher, "_read_installed_torch_cuda", return_value="13.0"),
        patch.object(launcher, "_detect_gpu", return_value=("NVIDIA GeForce RTX 2080", (13, 5))),
    ):
        launcher._print_gpu_diagnostics()
    out = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "GPU: NVIDIA GeForce RTX 2080 (PyTorch CUDA 13.0, driver CUDA 13.5)" in out

    with (
        patch.object(launcher, "_read_installed_torch_cuda", return_value=None),
        patch.object(launcher, "_detect_gpu", return_value=("NVIDIA GeForce RTX 2080", (13, 5))),
    ):
        launcher._print_gpu_diagnostics()
    out_cpu = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "running on CPU" in out_cpu
    assert "CPU-only PyTorch" in out_cpu

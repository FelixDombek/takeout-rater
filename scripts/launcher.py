#!/usr/bin/env python3
"""takeout-rater one-step launcher.

Usage (after ``git clone``):

    ./run          # macOS / Linux
    run.bat        # Windows

What this script does
---------------------
1. Validates the Python version (3.12+).
2. Creates a local virtual environment in ``.venv/`` if it doesn't exist.
3. Installs/updates dependencies the first time, or when ``pyproject.toml``
   has changed (detected via a SHA-256 hash stored in ``.venv/.deps_hash``).
   3a. Before installing the rest of the package, installs the correct
       CUDA-enabled torch wheel when an NVIDIA GPU is detected.
4. Prints GPU/CUDA diagnostics (via CUDA driver API + torch version metadata,
   without importing torch) and adds TensorRT libraries to the PATH, if found.
5. Starts the ``takeout-rater serve`` server in a subprocess.
6. Waits for the server to become ready (polls ``/health``).
7. Opens the default browser to the UI.
8. Forwards the server's output to the terminal.
9. On Ctrl-C, shuts the server down cleanly.

The server itself handles the "Takeout path not configured" case — it shows
a browser-based setup page when the library path has not been set yet.
"""

from __future__ import annotations

import ast
import ctypes
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
import xml.etree.ElementTree as ET
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MIN_PYTHON = (3, 12)
ROOT = Path(__file__).resolve().parent.parent  # repository root
VENV = ROOT / ".venv"
DEPS_HASH_FILE = VENV / ".deps_hash"
PORT = 8765
HOST = "127.0.0.1"
HEALTH_URL = f"http://{HOST}:{PORT}/health"
READY_TIMEOUT = 60  # seconds to wait for the server to start

# Exit code that the `serve` command emits when the on-disk database was built
# by an incompatible schema version.
# NOTE: keep in sync with _EXIT_SCHEMA_MISMATCH in src/takeout_rater/cli.py.
_EXIT_SCHEMA_MISMATCH: int = 3

# Sub-directory and filename used by the library database (mirrors connection.py).
_STATE_SUBDIR = "takeout-rater"
_DB_FILENAME = "library.sqlite"

# Dependency definition files whose content determines whether a reinstall is
# needed.  Add ``requirements*.txt`` here if you introduce them in future.
_DEP_FILES = ["pyproject.toml"]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _log(msg: str, *, end: str = "\n") -> None:
    """Print a launcher status line immediately (flushed)."""
    print(f"[launcher] {msg}", end=end, flush=True)


def _log_done(msg: str) -> None:
    """Append a completion result to the current in-progress status line."""
    print(f" {msg}", flush=True)


def _python_ok() -> bool:
    return sys.version_info >= MIN_PYTHON


def _venv_python() -> Path:
    if sys.platform == "win32":
        return VENV / "Scripts" / "python.exe"
    return VENV / "bin" / "python"


def _compute_deps_hash() -> str:
    h = hashlib.sha256()
    for name in _DEP_FILES:
        f = ROOT / name
        if f.exists():
            h.update(f.read_bytes())
    return h.hexdigest()


def _check_install_status() -> tuple[bool, str]:
    """Return ``(needs_install, status_summary)`` for the local venv and deps."""
    venv_py = _venv_python()
    if not venv_py.exists():
        return True, f"venv python not found at {venv_py} (setup required)."
    if not DEPS_HASH_FILE.exists():
        return True, f"dependency hash not found at {DEPS_HASH_FILE} (setup required)."
    stored = DEPS_HASH_FILE.read_text().strip()
    current = _compute_deps_hash()
    if stored != current:
        return True, f"{', '.join(_DEP_FILES)} changed (reinstall required)."
    return False, "up to date."


def _needs_install() -> bool:
    needs, _reason = _check_install_status()
    return needs


def _run(cmd: list[str], **kwargs) -> None:  # type: ignore[type-arg]
    """Run a command, raising on non-zero exit."""
    subprocess.run(cmd, check=True, **kwargs)


def _create_venv() -> None:
    _log(f"Creating virtual environment at {VENV} ...", end="")
    _run([sys.executable, "-m", "venv", str(VENV)])
    _log_done("done.")


def _install_deps() -> None:
    venv_py = str(_venv_python())
    _log("Upgrading pip in virtual environment ...")
    _run([venv_py, "-m", "pip", "install", "--upgrade", "pip"])
    _log(f"Installing takeout-rater in editable mode from {ROOT} ...")
    _run([venv_py, "-m", "pip", "install", "-e", str(ROOT)])
    _log(f"Saving dependency hash to {DEPS_HASH_FILE} ...", end="")
    DEPS_HASH_FILE.write_text(_compute_deps_hash())
    _log_done("done.")


def _wait_for_server(proc: subprocess.Popen[bytes], timeout: int = READY_TIMEOUT) -> bool:
    """Poll the health endpoint until it responds or *timeout* seconds pass.

    Returns ``False`` immediately if *proc* has already exited (to avoid
    waiting the full timeout after a crash).

    Prints elapsed-time progress every 10 seconds so the user can see that
    the launcher is still waiting (the server may be loading heavy ML libraries
    on first startup).
    """
    _log(f"Polling {HEALTH_URL} (timeout={timeout}s) ...")
    start = time.monotonic()
    deadline = start + timeout
    last_report = start
    _PROGRESS_INTERVAL = 10  # seconds between progress lines
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            # Server process has exited — no point waiting further.
            _log(f"Server process exited early with return code {proc.returncode}.")
            return False
        try:
            with urllib.request.urlopen(HEALTH_URL, timeout=1):
                elapsed = time.monotonic() - start
                _log(f"Server health check succeeded after {elapsed:.2f}s.")
                return True
        except (urllib.error.URLError, OSError):
            now = time.monotonic()
            if now - last_report >= _PROGRESS_INTERVAL:
                elapsed = int(now - start)
                _log(f"Still waiting for server to start ... ({elapsed}s elapsed)")
                last_report = now
            time.sleep(0.4)
    _log(f"Timed out waiting for {HEALTH_URL} after {timeout}s.")
    return False


# Mapping of (major, minor) CUDA version to PyTorch wheel index suffix.
# Versions older than the oldest entry are not supported.
_CUDA_WHL_MAP: list[tuple[tuple[int, int], str]] = [
    ((13, 0), "cu130"),
    ((12, 8), "cu128"),
    ((12, 6), "cu126"),
    ((12, 4), "cu124"),
    ((12, 1), "cu121"),
]
_PYTORCH_WHL_BASE = "https://download.pytorch.org/whl"
_MIN_SUPPORTED_CUDA = (12, 1)


def _detect_gpu_from_driver() -> tuple[str | None, tuple[int, int]] | None:
    """Query GPU name and CUDA driver version directly via the CUDA Driver C API.

    Uses ``nvcuda.dll`` on Windows or ``libcuda.so.1`` on Linux to call
    ``cuInit``, ``cuDeviceGetCount``, ``cuDriverGetVersion``, and
    ``cuDeviceGet`` / ``cuDeviceGetName``.  Returns ``None`` if no driver
    library or CUDA-capable GPU is present.
    """
    try:
        if sys.platform == "win32":
            win_dll = getattr(ctypes, "WinDLL", None)
            lib = win_dll("nvcuda.dll") if win_dll is not None else ctypes.CDLL("nvcuda.dll")
        elif sys.platform == "darwin":
            return None
        else:
            lib = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None

    try:
        if lib.cuInit(0) != 0:
            return None
        device_count = ctypes.c_int(0)
        if lib.cuDeviceGetCount(ctypes.byref(device_count)) != 0 or device_count.value <= 0:
            return None
        driver_version = ctypes.c_int(0)
        if lib.cuDriverGetVersion(ctypes.byref(driver_version)) != 0 or driver_version.value <= 0:
            return None
    except (AttributeError, OSError):
        return None

    gpu_name: str | None = None
    try:
        dev = ctypes.c_int(0)
        buf = ctypes.create_string_buffer(256)
        if lib.cuDeviceGet(ctypes.byref(dev), 0) == 0 and lib.cuDeviceGetName(buf, 256, dev) == 0:
            decoded = buf.value.decode("utf-8", errors="replace").strip()
            if decoded:
                gpu_name = decoded
    except (AttributeError, OSError):
        pass

    return gpu_name, (driver_version.value // 1000, (driver_version.value % 1000) // 10)


def _detect_cuda_version_from_driver() -> tuple[int, int] | None:
    """Return ``(major, minor)`` CUDA version via the CUDA Driver C API, or ``None``."""
    info = _detect_gpu_from_driver()
    return info[1] if info is not None else None


def _detect_gpu_from_nvidia_smi() -> tuple[str | None, tuple[int, int]] | None:
    """Fallback: query ``nvidia-smi -q -x`` and read GPU name and ``<cuda_version>``."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "-q", "-x"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    try:
        root = ET.fromstring(result.stdout)
    except ET.ParseError:
        return None

    attached_raw = root.findtext("attached_gpus")
    if attached_raw is not None:
        try:
            if int(attached_raw.strip()) <= 0:
                return None
        except ValueError:
            pass

    ver_text = (root.findtext("cuda_version") or "").strip()
    parts = ver_text.split(".")
    if len(parts) < 2:
        return None
    try:
        cuda_ver = (int(parts[0]), int(parts[1]))
    except ValueError:
        return None

    gpu_name = (root.findtext(".//gpu/product_name") or "").strip() or None
    return gpu_name, cuda_ver


def _detect_cuda_version_from_nvidia_smi() -> tuple[int, int] | None:
    """Fallback: query ``nvidia-smi -q -x`` and read ``<cuda_version>`` from XML."""
    info = _detect_gpu_from_nvidia_smi()
    return info[1] if info is not None else None


def _detect_gpu() -> tuple[str | None, tuple[int, int]] | None:
    """Return ``(gpu_name, (major, minor))`` for the primary NVIDIA GPU, or ``None``."""
    info = _detect_gpu_from_driver()
    if info is not None:
        return info
    return _detect_gpu_from_nvidia_smi()


def _detect_cuda_version() -> tuple[int, int] | None:
    """Return the ``(major, minor)`` CUDA version supported by the GPU driver.

    Queries the CUDA Driver C API directly first, falling back to structured
    XML output from ``nvidia-smi -q -x`` if the driver library cannot be loaded
    directly (for example in some container or WSL setups).
    """
    version = _detect_cuda_version_from_driver()
    if version is not None:
        return version
    return _detect_cuda_version_from_nvidia_smi()


def _read_installed_torch_cuda() -> str | None:
    """Read ``torch.version.cuda`` from ``.venv``'s ``torch/version.py`` without importing torch.

    Returns the CUDA version string (e.g. ``"13.0"``), or ``None`` if torch is
    not installed or is a CPU-only build.
    """
    candidates: list[Path] = []
    if sys.platform == "win32":
        candidates.append(VENV / "Lib" / "site-packages" / "torch" / "version.py")
    else:
        candidates.extend(sorted(VENV.glob("lib/python*/site-packages/torch/version.py")))
        candidates.append(VENV / "Lib" / "site-packages" / "torch" / "version.py")

    for version_file in candidates:
        if not version_file.is_file():
            continue
        try:
            tree = ast.parse(version_file.read_text(encoding="utf-8"))
        except (OSError, SyntaxError):
            continue
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if node.target.id == "cuda" and isinstance(node.value, ast.Constant):
                    val = node.value.value
                    return str(val) if isinstance(val, str) and val else None
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Name)
                        and target.id == "cuda"
                        and isinstance(node.value, ast.Constant)
                    ):
                        val = node.value.value
                        return str(val) if isinstance(val, str) and val else None
    return None


def _cuda_to_whl_url(cuda_ver: tuple[int, int]) -> str | None:
    """Map a ``(major, minor)`` CUDA version to the matching wheel index URL.

    Returns ``None`` when *cuda_ver* is older than the oldest supported entry
    in ``_CUDA_WHL_MAP``.
    """
    if cuda_ver < _MIN_SUPPORTED_CUDA:
        return None
    # Walk the map from newest to oldest; return the first entry whose
    # minimum version is satisfied.
    for min_ver, suffix in _CUDA_WHL_MAP:
        if cuda_ver >= min_ver:
            return f"{_PYTORCH_WHL_BASE}/{suffix}"
    return None


def _install_torch() -> None:
    """Install a CUDA-enabled torch wheel when an NVIDIA GPU is available.

    This must be called *before* ``_install_deps()`` so that the CUDA wheel
    takes precedence over the CPU-only wheel that PyPI would supply via the
    ``torch>=2.2`` dependency in ``pyproject.toml``.

    If ``nvidia-smi`` is absent, fails, or reports an unsupported CUDA
    version, the function returns without doing anything and the CPU wheel
    installed by ``pip install -e .`` will be used instead.
    """
    _log("Checking NVIDIA CUDA driver version ...", end="")
    cuda_ver = _detect_cuda_version()
    if cuda_ver is None:
        _log_done("not found (using CPU PyTorch).")
        return

    cuda_str = f"{cuda_ver[0]}.{cuda_ver[1]}"
    _log_done(f"CUDA {cuda_str}.")

    whl_url = _cuda_to_whl_url(cuda_ver)
    if whl_url is None:
        _log(
            f"CUDA {cuda_str} detected but no compatible PyTorch wheel is available "
            "-- falling back to CPU torch."
        )
        return

    # Check whether the currently installed torch already matches.
    venv_py = str(_venv_python())
    _log("Checking currently installed PyTorch CUDA version in .venv ...", end="")
    installed_cuda = _read_installed_torch_cuda() or ""
    expected_suffix = whl_url.rsplit("/", 1)[-1]  # e.g. "cu121"
    if installed_cuda:
        normalised = "cu" + installed_cuda.replace(".", "")
        if normalised == expected_suffix:
            _log_done(f"already matches {expected_suffix}.")
            return  # already correct CUDA build
        _log_done(f"found {installed_cuda} (want {expected_suffix}).")
    else:
        _log_done("not installed.")

    _log(f"Installing PyTorch with CUDA {cuda_str} support ({whl_url}) ...")
    _run(
        [
            venv_py,
            "-m",
            "pip",
            "install",
            "torch",
            "torchvision",
            "--index-url",
            whl_url,
        ]
    )
    _log("PyTorch installation complete.")


def _print_gpu_diagnostics() -> None:
    """Print a one-line summary of GPU/CUDA availability without importing torch.

    Reads the CUDA driver C API (``nvcuda.dll`` / ``libcuda.so.1``) and
    ``.venv``'s ``torch/version.py`` directly (~30 ms) instead of spawning a
    throwaway subprocess to ``import torch`` (~3–5 s of DLL loading).
    """
    _log("Checking PyTorch GPU/CUDA availability ...", end="")
    torch_cuda = _read_installed_torch_cuda()
    gpu = _detect_gpu()
    if torch_cuda and gpu is not None:
        gpu_name, driver_ver = gpu
        label = gpu_name or "CUDA GPU"
        driver_str = f"{driver_ver[0]}.{driver_ver[1]}"
        _log_done(f"GPU: {label} (PyTorch CUDA {torch_cuda}, driver CUDA {driver_str})")
    elif gpu is not None:
        gpu_name, _ = gpu
        label = gpu_name or "NVIDIA GPU"
        _log_done(f"GPU: none -- running on CPU ({label} detected, CPU-only PyTorch installed)")
    else:
        _log_done("GPU: none -- running on CPU")


def _get_db_path() -> Path | None:
    """Return the path to the library database as stored in user-local config.

    Returns ``None`` if the config file is absent, malformed, or does not
    contain a ``db_root`` entry.
    """
    config_files = [
        Path.home() / ".takeout_rater" / "config.json",
        ROOT / ".takeout-rater.json",
    ]
    for config_file in config_files:
        try:
            data = json.loads(config_file.read_text(encoding="utf-8"))
            raw_db_root = data.get("db_root")
            if raw_db_root:
                return Path(raw_db_root) / _STATE_SUBDIR / _DB_FILENAME
        except (FileNotFoundError, json.JSONDecodeError):
            pass
    return None


def _prompt_and_delete_db(db_path: Path) -> bool:
    """Ask the user whether to delete *db_path*, then delete it if they agree.

    Also removes the accompanying WAL and SHM sidecar files when present.

    Returns ``True`` when the database was deleted, ``False`` otherwise.
    """
    print(
        f"\nThe library database at:\n  {db_path}\n"
        "was created by an older version of takeout-rater and is no longer\n"
        "compatible.  It must be deleted so a new library can be built."
    )
    try:
        answer = input("Delete the old database and start fresh? [y/N] ").strip().lower()
    except EOFError:
        print()
        return False
    if answer in ("y", "yes"):
        db_path.unlink(missing_ok=True)
        # Remove WAL / SHM sidecars that SQLite may have left behind.
        for suffix in ("-wal", "-shm"):
            (db_path.parent / (db_path.name + suffix)).unlink(missing_ok=True)
        print("Database deleted.")
        return True
    return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    _log(f"Launcher started (Python {sys.version.split()[0]}, pid={os.getpid()}, root={ROOT})")

    # ------------------------------------------------------------------
    # 1. Python version check
    # ------------------------------------------------------------------
    _log(f"Checking Python version (requires >={MIN_PYTHON[0]}.{MIN_PYTHON[1]}) ...", end="")
    if not _python_ok():
        _log_done(f"FAILED ({sys.version.split()[0]}).")
        v = ".".join(str(x) for x in MIN_PYTHON)
        print(
            f"Error: Python {v}+ is required, but you are running "
            f"{sys.version.split()[0]}.\n"
            "Download the latest Python from https://www.python.org/downloads/",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(1)
    _log_done(f"OK ({sys.version.split()[0]}).")

    # ------------------------------------------------------------------
    # 2. Virtual environment + dependency install
    # ------------------------------------------------------------------
    _log(f"Checking virtual environment and dependencies ({VENV}) ...", end="")
    needs_install, install_status = _check_install_status()
    _log_done(install_status)
    if needs_install:
        _log("Setting up environment (first run or dependencies changed) ...")
        if not _venv_python().exists():
            _create_venv()
        _install_torch()
        _install_deps()
        _log("Environment setup complete.")

    # ------------------------------------------------------------------
    # 3. GPU diagnostics + TensorRT binaries setup
    # ------------------------------------------------------------------
    _print_gpu_diagnostics()

    TENSORRT_BIN_DIR = ROOT / "tensorrt_bin"
    _log(f"Checking TensorRT library folder at {TENSORRT_BIN_DIR} ...", end="")
    if os.path.exists(TENSORRT_BIN_DIR):
        add_dll_directory = getattr(os, "add_dll_directory", None)
        if add_dll_directory is not None:
            add_dll_directory(str(TENSORRT_BIN_DIR))
        os.environ["PATH"] = str(TENSORRT_BIN_DIR) + os.pathsep + os.environ["PATH"]
        _log_done("added for faster face detection.")
    else:
        _log_done("not found.")

    # ------------------------------------------------------------------
    # 4. Launch server
    # ------------------------------------------------------------------
    venv_py = str(_venv_python())
    cmd = [
        venv_py,
        "-u",
        "-m",
        "takeout_rater",
        "serve",
        "--host",
        HOST,
        "--port",
        str(PORT),
    ]
    _log(f"Starting server on http://{HOST}:{PORT}/ ...")
    _log(f"Spawning server subprocess: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, cwd=str(ROOT))
    _log(f"Server subprocess started (pid={proc.pid}).")

    # ------------------------------------------------------------------
    # 5. Wait for readiness, then open browser
    # ------------------------------------------------------------------
    if _wait_for_server(proc):
        _log(f"Opening browser at http://{HOST}:{PORT}/ ...", end="")
        webbrowser.open(f"http://{HOST}:{PORT}/")
        _log_done("done.")
    elif proc.poll() is not None and proc.returncode == _EXIT_SCHEMA_MISMATCH:
        # ------------------------------------------------------------------
        # 5a. Schema mismatch: offer to delete the old database and restart
        # ------------------------------------------------------------------
        _log(
            f"Server exited with schema mismatch code ({_EXIT_SCHEMA_MISMATCH}); "
            "resolving database path ..."
        )
        db_path = _get_db_path()
        if db_path is None or not db_path.exists():
            print(
                "error: incompatible database detected but its path could not be\n"
                "       determined from the local config.  Please delete the file\n"
                f"       manually ({_STATE_SUBDIR}/{_DB_FILENAME} inside your\n"
                "       library folder) and run the launcher again.",
                file=sys.stderr,
                flush=True,
            )
            sys.exit(1)
        _log(f"Found incompatible database at {db_path}; prompting user ...")
        if not _prompt_and_delete_db(db_path):
            _log("Startup aborted -- database not deleted.")
            sys.exit(0)
        # Restart the server with a fresh database.
        _log(f"Restarting server on http://{HOST}:{PORT}/ ...")
        proc = subprocess.Popen(cmd, cwd=str(ROOT))
        _log(f"Server subprocess restarted (pid={proc.pid}).")
        if _wait_for_server(proc):
            _log(f"Opening browser at http://{HOST}:{PORT}/ ...", end="")
            webbrowser.open(f"http://{HOST}:{PORT}/")
            _log_done("done.")
        else:
            _log(
                f"Warning: server did not respond at {HEALTH_URL} within "
                f"{READY_TIMEOUT}s. Opening browser anyway ..."
            )
            webbrowser.open(f"http://{HOST}:{PORT}/")
    else:
        _log(
            f"Warning: server did not respond at {HEALTH_URL} within "
            f"{READY_TIMEOUT}s. Opening browser anyway ..."
        )
        webbrowser.open(f"http://{HOST}:{PORT}/")

    # ------------------------------------------------------------------
    # 6. Keep running; forward Ctrl-C to the server
    # ------------------------------------------------------------------
    def _shutdown(_signum: int, _frame: object) -> None:
        _log("Shutdown signal received; terminating server ...")
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _log("Server did not exit within 5s; killing process ...")
            proc.kill()
        _log("Server stopped.")
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _shutdown)

    _log("Server running; waiting for process exit (press Ctrl-C to stop).")
    proc.wait()
    _log(f"Server process exited with code {proc.returncode}.")


if __name__ == "__main__":
    main()

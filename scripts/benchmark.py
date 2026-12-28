#!/usr/bin/env python3
"""End-to-end throughput benchmark for takeout-rater import, scoring, and face detection.

Generates a synthetic library of unique JPEG images (default: 1,000), then
measures throughput across:

1. **Import / indexing** (``run_index``) for every combination of CLIP
   accelerator (``torch``, ``onnx``, ``tensorrt``) and CLIP batch size
   (``64, 96, 128, 160``).
2. **Each available scorer & variant** (``run_scorer``) across scoring batch
   sizes (``64, 128, 256``), plus the shared-decode ``run_scorer_group`` pass
   used by "Run all scorers".
3. **Face detection** (``FaceDetector``) across its accelerators
   (``gpu``, ``tensorrt``).

Usage::

    python scripts/benchmark.py
    python scripts/benchmark.py --num-images 1000 --json-out bench.json
    python scripts/benchmark.py --num-images 200 --accelerators torch,onnx --import-batch-sizes 64,128
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import importlib.util
import json
import os
import platform
import sqlite3
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Allow running directly as ``python scripts/benchmark.py`` without editable install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

DEFAULT_NUM_IMAGES = 1000
DEFAULT_IMAGE_SIZE: tuple[int, int] = (4000, 3000)
DEFAULT_IMPORT_ACCELERATORS: tuple[str, ...] = ("torch", "torch-fp32", "onnx", "tensorrt")
DEFAULT_IMPORT_BATCH_SIZES: tuple[int, ...] = (64, 96, 128, 160)
DEFAULT_SCORE_BATCH_SIZES: tuple[int, ...] = (64, 128, 256)
DEFAULT_FACE_ACCELERATORS: tuple[str, ...] = ("gpu", "tensorrt")

# Synthesize pattern at most at this long-edge size before resizing to target
# dimensions so 1,000 x 12 MP (4000x3000) JPEGs generate quickly without
# multi-gigabyte temporary float32 allocations.
_MAX_SYNTH_DIM = 1000


@dataclass
class ImportBenchmarkResult:
    requested_accelerator: str
    actual_accelerator: str
    fp16: bool
    batch_size: int
    images: int
    warmup_s: float
    elapsed_s: float
    throughput_img_s: float
    clip_infer_s: float
    clip_first_infer_s: float
    clip_throughput_img_s: float
    clip_steady_img_s: float
    clip_embeddings: int
    error: str | None = None


@dataclass
class ScorerBenchmarkResult:
    scorer_id: str
    variant_id: str
    batch_size: int
    images: int
    warmup_s: float
    elapsed_s: float
    throughput_img_s: float
    ms_per_img: float
    from_clip_embeddings: int
    status: str = "ok"
    error: str | None = None


@dataclass
class SharedPassBenchmarkResult:
    batch_size: int
    passes: int
    variants: int
    images: int
    warmup_s: float
    elapsed_s: float
    throughput_img_s: float
    error: str | None = None


@dataclass
class FaceBenchmarkResult:
    requested_accelerator: str
    active_providers: str
    images: int
    faces_detected: int
    warmup_s: float
    elapsed_s: float
    throughput_img_s: float
    status: str = "ok"
    error: str | None = None


@dataclass
class BenchmarkReport:
    num_images: int
    image_size: tuple[int, int]
    generate_s: float
    hardware: dict[str, Any]
    imports: list[ImportBenchmarkResult]
    scorers: list[ScorerBenchmarkResult]
    shared_passes: list[SharedPassBenchmarkResult]
    faces: list[FaceBenchmarkResult]


def _sync_cuda() -> None:
    """Wait for queued CUDA work to finish so wall-clock timings are accurate."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        with contextlib.suppress(Exception):
            if torch_mod.cuda.is_available():
                torch_mod.cuda.synchronize()


def _release_gpu_memory() -> None:
    """Release cached GPU memory between benchmark runs."""
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        with contextlib.suppress(Exception):
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()


class _JobCounter:
    """Simple ``[i/N]`` counter shared across benchmark phases."""

    def __init__(self, total: int) -> None:
        self.total = max(1, total)
        self.current = 0

    def next_prefix(self) -> str:
        self.current += 1
        return f"[{self.current}/{self.total}]"


class _LiveProgress:
    """Single-line live progress printer with rate and ETA."""

    def __init__(self, prefix: str, *, enabled: bool = True, interval_s: float = 0.5) -> None:
        self._prefix = prefix
        self._enabled = enabled
        self._is_tty = enabled and sys.stdout.isatty()
        self._interval_s = interval_s if self._is_tty else max(interval_s, 5.0)
        self._started = time.perf_counter()
        self._last_print = 0.0
        self._last_len = 0

    def update(self, done: int, total: int, extra: str = "") -> None:
        if not self._enabled or total <= 0:
            return
        now = time.perf_counter()
        if done < total and (now - self._last_print) < self._interval_s:
            return
        self._last_print = now
        elapsed = max(now - self._started, 1e-6)
        rate = done / elapsed
        pct = min(100.0, (done / total) * 100.0)
        eta = (total - done) / rate if rate > 0 and done < total else 0.0
        suffix = f" · {extra}" if extra else ""
        line = (
            f"         {self._prefix} {done}/{total} ({pct:5.1f}%) · "
            f"{rate:6.1f} img/s · ETA {eta:5.1f}s{suffix}"
        )
        if self._is_tty:
            pad = max(0, self._last_len - len(line))
            print(f"\r{line}{' ' * pad}", end="", flush=True)
            self._last_len = len(line)
        else:
            print(line, flush=True)

    def clear(self) -> None:
        if self._is_tty and self._last_len:
            print(f"\r{' ' * self._last_len}\r", end="", flush=True)
            self._last_len = 0


def _hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda_version"] = torch.version.cuda
    except Exception:  # noqa: BLE001
        info["torch"] = None
    try:
        import onnxruntime as ort

        info["onnxruntime"] = ort.__version__
        info["ort_providers"] = list(ort.get_available_providers())
    except Exception:  # noqa: BLE001
        info["onnxruntime"] = None
    return info


def _generate_one_image(args: tuple[Path, int, int, tuple[int, int]]) -> Path:
    """Write a deterministic, non-uniform RGB JPEG of exact ``(width, height)``."""
    import numpy as np
    from PIL import Image

    album_dir, idx, seed, (target_w, target_h) = args
    scale = min(1.0, _MAX_SYNTH_DIM / max(target_w, target_h))
    w = max(16, int(round(target_w * scale)))
    h = max(16, int(round(target_h * scale)))
    rng = np.random.default_rng(seed + idx)

    # Smooth 2-D colour gradient + low-frequency waves + subtle noise so each
    # image is unique (distinct SHA-256) and non-constant (safe for BRISQUE/sharpness).
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)

    c0 = rng.uniform(20.0, 220.0, size=3).astype(np.float32)
    c1 = rng.uniform(20.0, 220.0, size=3).astype(np.float32)
    freq_x = float(rng.uniform(2.0, 8.0))
    freq_y = float(rng.uniform(2.0, 8.0))
    phase = float(rng.uniform(0.0, 6.283))

    wave = (0.5 + 0.5 * np.sin(gx * freq_x * 6.283 + gy * freq_y * 6.283 + phase)).astype(
        np.float32
    )
    img = (
        c0[None, None, :] * (1.0 - gx[:, :, None])
        + c1[None, None, :] * gy[:, :, None]
        + 35.0 * wave[:, :, None]
    )
    noise = rng.normal(0.0, 8.0, size=(h, w, 3)).astype(np.float32)
    arr = np.clip(img + noise, 0.0, 255.0).astype(np.uint8)

    pil_img = Image.fromarray(arr, mode="RGB")
    if (w, h) != (target_w, target_h):
        pil_img = pil_img.resize((target_w, target_h), Image.Resampling.BILINEAR)

    out_path = album_dir / f"bench_{idx:05d}.jpg"
    pil_img.save(out_path, format="JPEG", quality=88)
    return out_path


def generate_synthetic_library(
    photos_dir: Path,
    count: int = DEFAULT_NUM_IMAGES,
    *,
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    seed: int = 1337,
    workers: int | None = None,
    verbose: bool = False,
) -> float:
    """Create *count* unique synthetic JPEG photos of size *image_size* under *photos_dir*.

    Returns the generation wall time in seconds.
    """
    album_dir = photos_dir / "Benchmark Album"
    album_dir.mkdir(parents=True, exist_ok=True)
    max_workers = workers or max(1, min(8, os.cpu_count() or 4))

    progress = _LiveProgress("gen", enabled=verbose)
    t0 = time.perf_counter()
    tasks = [(album_dir, i, seed, image_size) for i in range(count)]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for done, _ in enumerate(pool.map(_generate_one_image, tasks), start=1):
            progress.update(done, count)
    progress.clear()
    return time.perf_counter() - t0


def _ensure_tensorrt_dlls_on_path() -> None:
    """Add repository-local ``tensorrt_bin`` to DLL search path when present."""
    trt_dir = _REPO_ROOT / "tensorrt_bin"
    if not trt_dir.is_dir():
        return
    add_dll_directory = getattr(os, "add_dll_directory", None)
    if add_dll_directory is not None:
        add_dll_directory(str(trt_dir))
    os.environ["PATH"] = str(trt_dir) + os.pathsep + os.environ.get("PATH", "")


def _warmup_clip_accelerator(accel: str, *, batch_size: int, fp16: bool) -> float:
    """Load/build/warm up the CLIP backend for *(accel, batch_size)* before timing.

    For TensorRT this builds and saves the ``.engine`` cache file for
    ``1..batch_size`` so engine compilation is measured separately from import
    throughput.  Returns warmup wall time in seconds.
    """
    from takeout_rater.config import get_model_cache_dir
    from takeout_rater.scoring.scorers import clip_backbone

    if not clip_backbone.is_available():
        return 0.0

    t0 = time.perf_counter()
    if accel in {"onnx", "cuda", "tensorrt", "auto"}:
        import numpy as np

        session_info = clip_backbone.get_clip_onnx_session(
            get_model_cache_dir("onnxruntime-clip"),
            accelerator=accel,
            max_batch_size=batch_size,
        )
        if session_info is not None:
            session, _preprocess, _providers = session_info
            dummy = np.zeros(
                (1, 3, clip_backbone.CLIP_IMAGE_SIZE, clip_backbone.CLIP_IMAGE_SIZE),
                dtype=np.float32,
            )
            session.run(None, {clip_backbone.CLIP_IMAGE_INPUT_NAME: dummy})
            del session, session_info
            _release_gpu_memory()
    else:
        import torch

        model, _preprocess, _tokenizer, device = clip_backbone.get_clip_model()
        dummy_t = torch.zeros(
            (1, 3, clip_backbone.CLIP_IMAGE_SIZE, clip_backbone.CLIP_IMAGE_SIZE),
            dtype=torch.float32,
            device=device,
        )
        with torch.inference_mode():
            if fp16 and str(device).startswith("cuda"):
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    model.encode_image(dummy_t)
            else:
                model.encode_image(dummy_t)
        _sync_cuda()
    return time.perf_counter() - t0


def benchmark_imports(
    photos_dir: Path,
    work_dir: Path,
    accelerators: tuple[str, ...],
    batch_sizes: tuple[int, ...],
    *,
    verbose: bool = True,
    counter: _JobCounter | None = None,
) -> tuple[list[ImportBenchmarkResult], Path | None]:
    """Run ``run_index`` for every ``(accelerator, batch_size)`` combination.

    Returns ``(results, last_db_root)`` where ``last_db_root`` points to a
    fully indexed library that downstream scorer benchmarks can reuse.
    """
    from takeout_rater.db.connection import open_library_db
    from takeout_rater.indexing.run import IndexProgress, run_index

    results: list[ImportBenchmarkResult] = []
    reusable_db_root: Path | None = None

    for accel_spec in accelerators:
        if accel_spec == "torch-fp32":
            accel, fp16 = "torch", False
        else:
            accel, fp16 = accel_spec, True

        for batch_size in batch_sizes:
            prefix = f"{counter.next_prefix()} " if counter is not None else ""
            label = f"import {accel_spec} (bs={batch_size})"
            if verbose:
                print(f"{prefix}{label} · warming up ...", flush=True)

            warmup_s = 0.0
            try:
                warmup_s = _warmup_clip_accelerator(accel, batch_size=batch_size, fp16=fp16)
            except Exception as exc:  # noqa: BLE001
                if verbose:
                    print(f"         warmup warning: {exc}", flush=True)

            if verbose:
                print(
                    f"{prefix}{label} · running (warmup/build={warmup_s:.2f}s) ...",
                    flush=True,
                )

            work_dir.mkdir(parents=True, exist_ok=True)
            db_root = Path(
                tempfile.mkdtemp(prefix=f"import_{accel_spec}_bs{batch_size}_", dir=work_dir)
            )
            conn = open_library_db(db_root)
            progress = _LiveProgress(f"{prefix}{accel_spec}/bs{batch_size}", enabled=verbose)

            def _on_idx_progress(
                p: IndexProgress,
                _prog: _LiveProgress = progress,
            ) -> None:
                if p.phase == "processing" and p.found > 0:
                    clip_status = str(p.diagnostics.get("clip_status", "") or "")
                    clip_done = int(p.diagnostics.get("clip_embeddings_computed", 0) or 0)
                    extra_parts: list[str] = []
                    if clip_done > 0:
                        extra_parts.append(f"clip {clip_done}/{p.found}")
                    if clip_status:
                        extra_parts.append(clip_status)
                    extra = " · ".join(extra_parts)
                    effective_done = (p.indexed + clip_done) // 2 if clip_status else p.indexed
                    _prog.update(effective_done, p.found, extra=extra)

            t0 = time.perf_counter()
            try:
                res = run_index(
                    photos_dir,
                    conn,
                    db_root=db_root,
                    on_progress=_on_idx_progress,
                    clip_accelerator=accel,
                    clip_batch_size=batch_size,
                    clip_fp16=fp16,
                )
                _sync_cuda()
                elapsed = time.perf_counter() - t0
                progress.clear()
                diag = res.diagnostics
                images = int(res.indexed)
                clip_infer_s = float(diag.get("clip_inference_seconds", 0.0) or 0.0)
                clip_first_s = float(diag.get("clip_first_inference_seconds", 0.0) or 0.0)
                clip_embs = int(diag.get("clip_embeddings_computed", 0) or 0)
                clip_batches = int(diag.get("clip_batches", 0) or 0)
                actual_accel = str(diag.get("clip_accelerator", "") or accel)
                clip_img_s = (clip_embs / clip_infer_s) if clip_infer_s > 0 else 0.0
                if clip_batches > 1 and clip_infer_s > clip_first_s:
                    steady_s = clip_infer_s - clip_first_s
                    steady_embs = max(0, clip_embs - min(batch_size, clip_embs))
                    clip_steady_s = (steady_embs / steady_s) if steady_s > 0 else clip_img_s
                else:
                    clip_steady_s = clip_img_s
                row = ImportBenchmarkResult(
                    requested_accelerator=accel_spec,
                    actual_accelerator=actual_accel,
                    fp16=fp16,
                    batch_size=batch_size,
                    images=images,
                    warmup_s=warmup_s,
                    elapsed_s=elapsed,
                    throughput_img_s=(images / elapsed) if elapsed > 0 else 0.0,
                    clip_infer_s=clip_infer_s,
                    clip_first_infer_s=clip_first_s,
                    clip_throughput_img_s=clip_img_s,
                    clip_steady_img_s=clip_steady_s,
                    clip_embeddings=clip_embs,
                    error=res.error,
                )
                if res.error is None and images > 0:
                    reusable_db_root = db_root
            except Exception as exc:  # noqa: BLE001
                elapsed = time.perf_counter() - t0
                progress.clear()
                row = ImportBenchmarkResult(
                    requested_accelerator=accel_spec,
                    actual_accelerator="error",
                    fp16=fp16,
                    batch_size=batch_size,
                    images=0,
                    warmup_s=warmup_s,
                    elapsed_s=elapsed,
                    throughput_img_s=0.0,
                    clip_infer_s=0.0,
                    clip_first_infer_s=0.0,
                    clip_throughput_img_s=0.0,
                    clip_steady_img_s=0.0,
                    clip_embeddings=0,
                    error=str(exc),
                )
            finally:
                conn.close()
                _release_gpu_memory()

            results.append(row)
            summary = (
                f"FAILED ({row.error})"
                if row.error
                else (
                    f"{row.images} imgs in {row.elapsed_s:.2f}s ({row.throughput_img_s:.1f} img/s) "
                    f"· actual={row.actual_accelerator} · CLIP steady={row.clip_steady_img_s:.1f} "
                    f"img/s (warmup={row.warmup_s:.2f}s, 1st={row.clip_first_infer_s:.2f}s)"
                )
            )
            if verbose:
                print(f"{prefix}{label}: {summary}", flush=True)

    return results, reusable_db_root


def _seed_favorites_for_personal_taste(conn: sqlite3.Connection) -> None:
    """Mark ~5% of assets (at least 10) as favorited so PersonalTasteScorer can run."""
    total = int(conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0])
    n_fav = min(total, max(10, total // 20))
    if n_fav > 0:
        conn.execute(
            "UPDATE assets SET favorited = 1 WHERE id IN "
            "(SELECT id FROM assets ORDER BY id LIMIT ?)",
            (n_fav,),
        )
        conn.commit()


def _close_scorer(scorer: Any) -> None:
    close_fn = getattr(scorer, "close", None)
    if callable(close_fn):
        with contextlib.suppress(Exception):
            close_fn()


def _warmup_scorer(scorer: Any, sample_thumb: Path | None, *, is_library: bool) -> None:
    """Trigger lazy model loading and CUDA/ORT warmup on a single sample."""
    if is_library:
        return
    if getattr(scorer, "consumes_clip_embeddings", False):
        import numpy as np

        scorer.score_clip_embeddings(np.zeros((1, 768), dtype=np.float32))
    elif sample_thumb is not None:
        scorer.score_batch([sample_thumb])
    _sync_cuda()


def benchmark_scorers(
    conn: sqlite3.Connection,
    thumbs_dir: Path,
    batch_sizes: tuple[int, ...],
    *,
    scorer_filter: set[str] | None = None,
    verbose: bool = True,
    counter: _JobCounter | None = None,
) -> list[ScorerBenchmarkResult]:
    """Run every available scorer & variant across *batch_sizes*."""
    from takeout_rater.scoring.pipeline import run_scorer
    from takeout_rater.scoring.scorers.base import LibraryScorer, ScorerNotApplicableError
    from takeout_rater.scoring.scorers.registry import list_scorers

    _seed_favorites_for_personal_taste(conn)
    sample_thumb = next(thumbs_dir.rglob("*.jpg"), None)
    results: list[ScorerBenchmarkResult] = []

    for cls in list_scorers(available_only=True):
        spec = cls.spec()
        if scorer_filter is not None and spec.scorer_id not in scorer_filter:
            continue

        is_library = issubclass(cls, LibraryScorer)
        # Whole-library scorers ignore per-image batch_size; benchmark once.
        sizes_for_scorer = (batch_sizes[0],) if is_library else batch_sizes

        for variant in spec.variants:
            for bs in sizes_for_scorer:
                prefix = f"{counter.next_prefix()} " if counter is not None else ""
                label = f"scorer {spec.scorer_id}/{variant.variant_id}"
                if not is_library:
                    label += f" (bs={bs})"
                if verbose:
                    print(f"{prefix}{label} ...", flush=True)

                conn.execute(
                    "DELETE FROM asset_scores WHERE scorer_id = ? AND variant_id = ?",
                    (spec.scorer_id, variant.variant_id),
                )
                conn.commit()

                scorer: Any = None
                warmup_s = 0.0
                diag: dict[str, Any] = {}
                progress = _LiveProgress(f"{prefix}{label}", enabled=verbose)

                def _diag_cb(d: dict[str, object], _sink: dict[str, Any] = diag) -> None:
                    _sink.update(d)

                def _prog_cb(
                    done: int,
                    total: int,
                    _p: _LiveProgress = progress,
                ) -> None:
                    _p.update(done, total)

                try:
                    t_warm = time.perf_counter()
                    scorer = cls.create(variant_id=variant.variant_id)
                    _warmup_scorer(scorer, sample_thumb, is_library=is_library)
                    warmup_s = time.perf_counter() - t_warm

                    t0 = time.perf_counter()
                    scored = run_scorer(
                        conn,
                        scorer,
                        thumbs_dir,
                        batch_size=bs,
                        skip_existing=False,
                        on_progress=_prog_cb,
                        on_diagnostics=_diag_cb,
                    )
                    _sync_cuda()
                    elapsed = time.perf_counter() - t0
                    progress.clear()
                    from_emb = int(diag.get("score_from_clip_embeddings", 0) or 0)
                    row = ScorerBenchmarkResult(
                        scorer_id=spec.scorer_id,
                        variant_id=variant.variant_id,
                        batch_size=0 if is_library else bs,
                        images=scored,
                        warmup_s=warmup_s,
                        elapsed_s=elapsed,
                        throughput_img_s=(scored / elapsed) if elapsed > 0 else 0.0,
                        ms_per_img=(elapsed * 1000.0 / scored) if scored > 0 else 0.0,
                        from_clip_embeddings=from_emb,
                        status="ok",
                    )
                except ScorerNotApplicableError as exc:
                    progress.clear()
                    row = ScorerBenchmarkResult(
                        scorer_id=spec.scorer_id,
                        variant_id=variant.variant_id,
                        batch_size=0 if is_library else bs,
                        images=0,
                        warmup_s=warmup_s,
                        elapsed_s=0.0,
                        throughput_img_s=0.0,
                        ms_per_img=0.0,
                        from_clip_embeddings=0,
                        status="skipped",
                        error=str(exc),
                    )
                except Exception as exc:  # noqa: BLE001
                    progress.clear()
                    row = ScorerBenchmarkResult(
                        scorer_id=spec.scorer_id,
                        variant_id=variant.variant_id,
                        batch_size=0 if is_library else bs,
                        images=0,
                        warmup_s=warmup_s,
                        elapsed_s=0.0,
                        throughput_img_s=0.0,
                        ms_per_img=0.0,
                        from_clip_embeddings=0,
                        status="error",
                        error=str(exc),
                    )
                finally:
                    if scorer is not None:
                        _close_scorer(scorer)
                    _release_gpu_memory()

                results.append(row)
                if row.status != "ok":
                    summary = f"{row.status.upper()} ({row.error})"
                else:
                    emb_note = (
                        f" · from_clip_emb={row.from_clip_embeddings}"
                        if row.from_clip_embeddings
                        else ""
                    )
                    summary = (
                        f"{row.images} imgs in {row.elapsed_s:.2f}s "
                        f"({row.throughput_img_s:.1f} img/s, {row.ms_per_img:.2f} ms/img)"
                        f" · warmup={row.warmup_s:.2f}s{emb_note}"
                    )
                if verbose:
                    print(f"{prefix}{label}: {summary}", flush=True)

    return results


def benchmark_shared_passes(
    conn: sqlite3.Connection,
    thumbs_dir: Path,
    batch_sizes: tuple[int, ...],
    *,
    scorer_filter: set[str] | None = None,
    verbose: bool = True,
    counter: _JobCounter | None = None,
) -> list[SharedPassBenchmarkResult]:
    """Benchmark ``run_scorer_group`` using the same memory-budgeted passes as 'Run all'."""
    from takeout_rater.scoring.pipeline import (
        default_group_budget_mb,
        plan_scorer_groups,
        run_scorer_group,
    )
    from takeout_rater.scoring.scorers.base import LibraryScorer, ScorerNotApplicableError
    from takeout_rater.scoring.scorers.registry import list_scorers

    available = [
        cls
        for cls in list_scorers(available_only=True)
        if scorer_filter is None or cls.spec().scorer_id in scorer_filter
    ]
    cls_by_id = {cls.spec().scorer_id: cls for cls in available}
    items = [(cls.spec().scorer_id, v.variant_id) for cls in available for v in cls.spec().variants]
    if not items:
        return []

    def _cost(item: tuple[str, str]) -> tuple[int, str | None]:
        cls = cls_by_id[item[0]]
        return cls.gpu_memory_estimate_mb(item[1]), cls.gpu_memory_share_key(item[1])

    library_items = [it for it in items if issubclass(cls_by_id[it[0]], LibraryScorer)]
    image_items = [it for it in items if it not in library_items]
    groups = plan_scorer_groups(image_items, _cost, default_group_budget_mb()) + [
        [it] for it in library_items
    ]
    total_assets = int(conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0])
    sample_thumb = next(thumbs_dir.rglob("*.jpg"), None)

    results: list[SharedPassBenchmarkResult] = []
    for bs in batch_sizes:
        prefix = f"{counter.next_prefix()} " if counter is not None else ""
        label = f"shared-pass ({len(items)} variants, {len(groups)} passes, bs={bs})"
        if verbose:
            print(f"{prefix}{label} ...", flush=True)
        conn.execute("DELETE FROM asset_scores")
        conn.commit()

        warmup_s = 0.0
        elapsed = 0.0
        err: str | None = None
        try:
            for pass_idx, group in enumerate(groups, start=1):
                scorers: list[Any] = []
                pass_prog: _LiveProgress | None = None
                try:
                    t_warm = time.perf_counter()
                    scorers = [cls_by_id[sid].create(variant_id=vid) for sid, vid in group]
                    for s in scorers:
                        _warmup_scorer(s, sample_thumb, is_library=isinstance(s, LibraryScorer))
                    warmup_s += time.perf_counter() - t_warm

                    pass_prog = _LiveProgress(
                        f"{prefix}pass {pass_idx}/{len(groups)}", enabled=verbose
                    )

                    def _pass_cb(
                        done: int,
                        total: int,
                        _p: _LiveProgress = pass_prog,
                    ) -> None:
                        _p.update(done, total)

                    t_pass = time.perf_counter()
                    run_scorer_group(
                        conn,
                        scorers,
                        thumbs_dir,
                        batch_size=bs,
                        skip_existing=False,
                        on_progress=_pass_cb,
                    )
                    _sync_cuda()
                    elapsed += time.perf_counter() - t_pass
                except ScorerNotApplicableError:
                    pass
                finally:
                    if pass_prog is not None:
                        pass_prog.clear()
                    for s in scorers:
                        _close_scorer(s)
                    _release_gpu_memory()
        except Exception as exc:  # noqa: BLE001
            err = str(exc)

        row = SharedPassBenchmarkResult(
            batch_size=bs,
            passes=len(groups),
            variants=len(items),
            images=total_assets,
            warmup_s=warmup_s,
            elapsed_s=elapsed,
            throughput_img_s=(total_assets / elapsed) if elapsed > 0 and err is None else 0.0,
            error=err,
        )
        results.append(row)
        summary = (
            f"FAILED ({err})"
            if err
            else (
                f"{total_assets} imgs across {len(items)} variants in {elapsed:.2f}s "
                f"({row.throughput_img_s:.1f} img/s) · warmup={warmup_s:.2f}s"
            )
        )
        if verbose:
            print(f"{prefix}{label}: {summary}", flush=True)

    return results


def benchmark_face_detection(
    thumbs_dir: Path,
    accelerators: tuple[str, ...],
    *,
    verbose: bool = True,
    counter: _JobCounter | None = None,
) -> list[FaceBenchmarkResult]:
    """Benchmark ``FaceDetector`` across its accelerators on all generated thumbnails."""
    from takeout_rater.faces.detector import FaceDetector

    if importlib.util.find_spec("insightface") is None or importlib.util.find_spec("cv2") is None:
        return []

    import cv2

    thumb_paths = sorted(thumbs_dir.rglob("*.jpg"))
    if not thumb_paths:
        return []

    results: list[FaceBenchmarkResult] = []
    for accel in accelerators:
        prefix = f"{counter.next_prefix()} " if counter is not None else ""
        label = f"faces ({accel})"
        if verbose:
            print(f"{prefix}{label} ({len(thumb_paths)} thumbs) ...", flush=True)

        warmup_s = 0.0
        t0 = time.perf_counter()
        progress = _LiveProgress(f"{prefix}faces/{accel}", enabled=verbose)
        try:
            t_warm = time.perf_counter()
            detector = FaceDetector(accelerator=accel)
            detector._ensure_loaded()
            # Run one probe image so TensorRT compiles/loads its engine before timing.
            probe_img = cv2.imread(str(thumb_paths[0]))
            if probe_img is not None:
                detector.detect_from_array(probe_img)
            _sync_cuda()
            warmup_s = time.perf_counter() - t_warm
            providers = ", ".join(detector.active_providers())

            t0 = time.perf_counter()
            faces_total = 0
            total_thumbs = len(thumb_paths)
            for idx, path in enumerate(thumb_paths, start=1):
                img = cv2.imread(str(path))
                if img is None:
                    continue
                faces_total += len(detector.detect_from_array(img))
                progress.update(idx, total_thumbs)
            _sync_cuda()
            elapsed = time.perf_counter() - t0
            progress.clear()
            row = FaceBenchmarkResult(
                requested_accelerator=accel,
                active_providers=providers,
                images=total_thumbs,
                faces_detected=faces_total,
                warmup_s=warmup_s,
                elapsed_s=elapsed,
                throughput_img_s=(total_thumbs / elapsed) if elapsed > 0 else 0.0,
                status="ok",
            )
        except Exception as exc:  # noqa: BLE001
            elapsed = time.perf_counter() - t0
            progress.clear()
            row = FaceBenchmarkResult(
                requested_accelerator=accel,
                active_providers="",
                images=len(thumb_paths),
                faces_detected=0,
                warmup_s=warmup_s,
                elapsed_s=elapsed,
                throughput_img_s=0.0,
                status="error",
                error=str(exc),
            )
        finally:
            _release_gpu_memory()

        results.append(row)
        summary = (
            f"FAILED ({row.error})"
            if row.status != "ok"
            else (
                f"{row.images} imgs in {row.elapsed_s:.2f}s ({row.throughput_img_s:.1f} img/s) "
                f"· warmup={row.warmup_s:.2f}s · providers={row.active_providers}"
            )
        )
        if verbose:
            print(f"{prefix}{label}: {summary}", flush=True)

    return results


def _format_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"

    def _fmt_row(cells: list[str]) -> str:
        return "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cells)) + " |"

    lines = [sep, _fmt_row(headers), sep]
    for r in rows:
        lines.append(_fmt_row(r))
    lines.append(sep)
    return "\n".join(lines)


def format_report(report: BenchmarkReport) -> str:
    """Format a :class:`BenchmarkReport` as human-readable tables."""
    sections: list[str] = []
    hw = report.hardware
    gpu_str = hw.get("gpu") or ("CPU only" if hw.get("cuda_available") is False else "unknown")
    sections.append(
        f"=== takeout-rater benchmark ({report.num_images} images @ "
        f"{report.image_size[0]}x{report.image_size[1]}, generated in "
        f"{report.generate_s:.2f}s) ===\n"
        f"Host: {hw.get('platform')} · Python {hw.get('python')} · "
        f"CPUs={hw.get('cpu_count')} · GPU={gpu_str}"
    )

    if report.imports:
        rows = [
            [
                r.requested_accelerator,
                r.actual_accelerator,
                str(r.batch_size),
                str(r.images),
                f"{r.warmup_s:.2f}s",
                f"{r.elapsed_s:.2f}s",
                f"{r.throughput_img_s:.1f}",
                f"{r.clip_first_infer_s:.2f}s",
                f"{r.clip_steady_img_s:.1f}",
                r.error or "ok",
            ]
            for r in report.imports
        ]
        sections.append(
            "\n--- Import / Indexing (run_index, steady-state after warmup/build) ---\n"
            + _format_table(
                [
                    "Accel",
                    "Actual",
                    "Batch",
                    "Imgs",
                    "Warmup",
                    "Total",
                    "Img/s",
                    "1st Batch",
                    "CLIP Img/s",
                    "Status",
                ],
                rows,
            )
        )

    if report.scorers:
        rows = [
            [
                r.scorer_id,
                r.variant_id,
                "lib" if r.batch_size == 0 else str(r.batch_size),
                str(r.images),
                f"{r.warmup_s:.2f}s",
                f"{r.elapsed_s:.2f}s",
                f"{r.throughput_img_s:.1f}",
                f"{r.ms_per_img:.2f}",
                str(r.from_clip_embeddings),
                r.status if r.status == "ok" else f"{r.status}: {r.error}",
            ]
            for r in report.scorers
        ]
        sections.append(
            "\n--- Individual Scorers (run_scorer, steady-state after warmup) ---\n"
            + _format_table(
                [
                    "Scorer",
                    "Variant",
                    "Batch",
                    "Imgs",
                    "Warmup",
                    "Time",
                    "Img/s",
                    "ms/img",
                    "CLIP Emb",
                    "Status",
                ],
                rows,
            )
        )

    if report.shared_passes:
        rows = [
            [
                str(r.batch_size),
                str(r.passes),
                str(r.variants),
                str(r.images),
                f"{r.warmup_s:.2f}s",
                f"{r.elapsed_s:.2f}s",
                f"{r.throughput_img_s:.1f}",
                r.error or "ok",
            ]
            for r in report.shared_passes
        ]
        sections.append(
            "\n--- Shared-Decode 'Run All' Passes (run_scorer_group, steady-state after warmup) ---\n"
            + _format_table(
                ["Batch", "Passes", "Variants", "Imgs", "Warmup", "Total", "Img/s", "Status"],
                rows,
            )
        )

    if report.faces:
        rows = [
            [
                r.requested_accelerator,
                r.active_providers or "-",
                str(r.images),
                str(r.faces_detected),
                f"{r.warmup_s:.2f}s",
                f"{r.elapsed_s:.2f}s",
                f"{r.throughput_img_s:.1f}",
                r.status if r.status == "ok" else f"{r.status}: {r.error}",
            ]
            for r in report.faces
        ]
        sections.append(
            "\n--- Face Detection (FaceDetector, steady-state after warmup/build) ---\n"
            + _format_table(
                ["Accel", "Providers", "Imgs", "Faces", "Warmup", "Time", "Img/s", "Status"],
                rows,
            )
        )

    return "\n".join(sections)


def _count_total_jobs(
    *,
    import_accelerators: tuple[str, ...],
    import_batch_sizes: tuple[int, ...],
    score_batch_sizes: tuple[int, ...],
    face_accelerators: tuple[str, ...],
    scorer_filter: set[str] | None,
    include_shared_passes: bool,
    include_faces: bool,
) -> int:
    """Compute the exact total number of benchmark job runs up front."""
    from takeout_rater.scoring.scorers.base import LibraryScorer
    from takeout_rater.scoring.scorers.registry import list_scorers

    n_imports = (
        len(import_accelerators) * len(import_batch_sizes)
        if import_accelerators and import_batch_sizes
        else 1
    )
    selected = [
        cls
        for cls in list_scorers(available_only=True)
        if scorer_filter is None or cls.spec().scorer_id in scorer_filter
    ]
    n_scorers = 0
    for cls in selected:
        per_variant = 1 if issubclass(cls, LibraryScorer) else len(score_batch_sizes)
        n_scorers += len(cls.spec().variants) * per_variant
    n_shared = len(score_batch_sizes) if (include_shared_passes and selected) else 0
    faces_ok = (
        include_faces
        and bool(face_accelerators)
        and importlib.util.find_spec("insightface") is not None
        and importlib.util.find_spec("cv2") is not None
    )
    n_faces = len(face_accelerators) if faces_ok else 0
    return max(1, n_imports + n_scorers + n_shared + n_faces)


def run_benchmark(
    *,
    num_images: int = DEFAULT_NUM_IMAGES,
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    import_accelerators: tuple[str, ...] = DEFAULT_IMPORT_ACCELERATORS,
    import_batch_sizes: tuple[int, ...] = DEFAULT_IMPORT_BATCH_SIZES,
    score_batch_sizes: tuple[int, ...] = DEFAULT_SCORE_BATCH_SIZES,
    face_accelerators: tuple[str, ...] = DEFAULT_FACE_ACCELERATORS,
    scorer_filter: set[str] | None = None,
    include_shared_passes: bool = True,
    include_faces: bool = True,
    work_dir: Path | None = None,
    verbose: bool = True,
) -> BenchmarkReport:
    """Run the full benchmark suite and return structured results."""
    from takeout_rater.db.connection import library_state_dir, open_library_db

    _ensure_tensorrt_dlls_on_path()
    # Keep ONNX Runtime C++ warning spam off stderr so live progress lines stay clean.
    os.environ.setdefault("TAKEOUT_RATER_ORT_VERBOSE", "3")
    hw = _hardware_info()

    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if work_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="takeout-rater-bench-")
        root = Path(tmp_ctx.name)
    else:
        root = work_dir
        root.mkdir(parents=True, exist_ok=True)

    try:
        photos_dir = root / "photos"
        if verbose:
            print(
                f"[setup] Generating {num_images} synthetic images "
                f"({image_size[0]}x{image_size[1]}) in {photos_dir} ...",
                flush=True,
            )
        generate_s = generate_synthetic_library(
            photos_dir, count=num_images, image_size=image_size, verbose=verbose
        )
        if verbose:
            print(
                f"[setup] Generated {num_images} images in {generate_s:.2f}s "
                f"({num_images / generate_s:.1f} img/s).",
                flush=True,
            )

        counter = _JobCounter(
            _count_total_jobs(
                import_accelerators=import_accelerators,
                import_batch_sizes=import_batch_sizes,
                score_batch_sizes=score_batch_sizes,
                face_accelerators=face_accelerators,
                scorer_filter=scorer_filter,
                include_shared_passes=include_shared_passes,
                include_faces=include_faces,
            )
        )

        import_results, db_root = benchmark_imports(
            photos_dir,
            root,
            import_accelerators,
            import_batch_sizes,
            verbose=verbose,
            counter=counter,
        )

        # Ensure we have an indexed DB even if --accelerators was empty.
        if db_root is None:
            fallback_results, db_root = benchmark_imports(
                photos_dir, root, ("torch",), (128,), verbose=verbose, counter=counter
            )
            import_results.extend(fallback_results)

        scorer_results: list[ScorerBenchmarkResult] = []
        shared_results: list[SharedPassBenchmarkResult] = []
        face_results: list[FaceBenchmarkResult] = []

        if db_root is not None:
            thumbs_dir = library_state_dir(db_root) / "thumbs"
            conn = open_library_db(db_root)
            try:
                scorer_results = benchmark_scorers(
                    conn,
                    thumbs_dir,
                    score_batch_sizes,
                    scorer_filter=scorer_filter,
                    verbose=verbose,
                    counter=counter,
                )
                if include_shared_passes:
                    shared_results = benchmark_shared_passes(
                        conn,
                        thumbs_dir,
                        score_batch_sizes,
                        scorer_filter=scorer_filter,
                        verbose=verbose,
                        counter=counter,
                    )
            finally:
                conn.close()

            if include_faces and face_accelerators:
                face_results = benchmark_face_detection(
                    thumbs_dir,
                    face_accelerators,
                    verbose=verbose,
                    counter=counter,
                )

        return BenchmarkReport(
            num_images=num_images,
            image_size=image_size,
            generate_s=generate_s,
            hardware=hw,
            imports=import_results,
            scorers=scorer_results,
            shared_passes=shared_results,
            faces=face_results,
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _parse_csv_str(raw: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _parse_csv_int(raw: str) -> tuple[int, ...]:
    return tuple(int(item.strip()) for item in raw.split(",") if item.strip())


def _parse_image_size(raw: str) -> tuple[int, int]:
    cleaned = raw.strip().lower().replace("×", "x")
    parts = cleaned.split("x")
    if len(parts) != 2:
        raise ValueError(f"Expected WIDTHxHEIGHT (e.g. 4000x3000), got {raw!r}")
    w, h = int(parts[0]), int(parts[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"Image dimensions must be positive, got {raw!r}")
    return w, h


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark takeout-rater import and scorers.")
    parser.add_argument(
        "--num-images",
        type=int,
        default=DEFAULT_NUM_IMAGES,
        help=f"Number of synthetic JPEG images to generate (default: {DEFAULT_NUM_IMAGES}).",
    )
    parser.add_argument(
        "--image-size",
        default=f"{DEFAULT_IMAGE_SIZE[0]}x{DEFAULT_IMAGE_SIZE[1]}",
        help=(
            "Dimensions of generated synthetic JPEGs as WIDTHxHEIGHT "
            f"(default: {DEFAULT_IMAGE_SIZE[0]}x{DEFAULT_IMAGE_SIZE[1]})."
        ),
    )
    parser.add_argument(
        "--accelerators",
        default=",".join(DEFAULT_IMPORT_ACCELERATORS),
        help=(
            "Comma-separated CLIP import accelerators (default: torch,torch-fp32,onnx,tensorrt)."
        ),
    )
    parser.add_argument(
        "--import-batch-sizes",
        default=",".join(str(b) for b in DEFAULT_IMPORT_BATCH_SIZES),
        help="Comma-separated CLIP import batch sizes (default: 64,96,128,160).",
    )
    parser.add_argument(
        "--score-batch-sizes",
        default=",".join(str(b) for b in DEFAULT_SCORE_BATCH_SIZES),
        help="Comma-separated scoring pipeline batch sizes (default: 64,128,256).",
    )
    parser.add_argument(
        "--face-accelerators",
        default=",".join(DEFAULT_FACE_ACCELERATORS),
        help="Comma-separated face detector accelerators (default: gpu,tensorrt).",
    )
    parser.add_argument(
        "--scorers",
        default="",
        help="Optional comma-separated scorer IDs to run (default: all available).",
    )
    parser.add_argument(
        "--skip-shared-passes",
        action="store_true",
        help="Skip the shared-decode run_scorer_group benchmark.",
    )
    parser.add_argument(
        "--skip-faces",
        action="store_true",
        help="Skip the FaceDetector accelerator benchmark.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Optional directory for generated images and temporary DBs (preserved on exit).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write full benchmark results as JSON.",
    )
    args = parser.parse_args(argv)

    scorer_filter = set(_parse_csv_str(args.scorers)) if args.scorers.strip() else None
    report = run_benchmark(
        num_images=args.num_images,
        image_size=_parse_image_size(args.image_size),
        import_accelerators=_parse_csv_str(args.accelerators),
        import_batch_sizes=_parse_csv_int(args.import_batch_sizes),
        score_batch_sizes=_parse_csv_int(args.score_batch_sizes),
        face_accelerators=_parse_csv_str(args.face_accelerators),
        scorer_filter=scorer_filter,
        include_shared_passes=not args.skip_shared_passes,
        include_faces=not args.skip_faces,
        work_dir=args.work_dir,
        verbose=True,
    )

    print()
    print(format_report(report))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

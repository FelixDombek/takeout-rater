"""Fast unit tests for ``scripts/benchmark.py``."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

_BENCH_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "benchmark.py"


def _load_benchmark_module() -> Any:
    spec = importlib.util.spec_from_file_location("takeout_rater_benchmark", _BENCH_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_generate_synthetic_library_creates_unique_varied_images(tmp_path: Path) -> None:
    from PIL import Image

    bench = _load_benchmark_module()
    photos_dir = tmp_path / "photos"

    elapsed = bench.generate_synthetic_library(
        photos_dir, count=8, image_size=(320, 240), seed=42, workers=2
    )
    assert elapsed >= 0.0

    files = sorted(photos_dir.rglob("*.jpg"))
    assert len(files) == 8
    with Image.open(files[0]) as im:
        assert im.size == (320, 240)

    # Every generated image must have a distinct SHA-256 so indexing doesn't dedupe them.
    hashes = {hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert len(hashes) == 8


def test_parse_image_size() -> None:
    bench = _load_benchmark_module()
    assert bench._parse_image_size("4000x3000") == (4000, 3000)
    assert bench._parse_image_size("1920X1080") == (1920, 1080)
    assert bench._parse_image_size("800×600") == (800, 600)
    with pytest.raises(ValueError):
        bench._parse_image_size("4000")
    with pytest.raises(ValueError):
        bench._parse_image_size("0x100")


def test_run_benchmark_end_to_end_small_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise import + scorer + shared-pass + table + JSON reporting without heavy ML models."""
    bench = _load_benchmark_module()
    monkeypatch.setattr("takeout_rater.scoring.scorers.clip_backbone.is_available", lambda: False)
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.siglip2_backbone.is_available", lambda: False
    )

    json_out = tmp_path / "out" / "report.json"
    rc = bench.main(
        [
            "--num-images",
            "6",
            "--image-size",
            "320x240",
            "--accelerators",
            "torch",
            "--import-batch-sizes",
            "4,8",
            "--score-batch-sizes",
            "4",
            "--scorers",
            "simple",
            "--skip-faces",
            "--work-dir",
            str(tmp_path / "work"),
            "--json-out",
            str(json_out),
        ]
    )
    assert rc == 0
    assert json_out.is_file()

    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["num_images"] == 6
    assert data["image_size"] == [320, 240]
    assert len(data["imports"]) == 2
    assert [r["batch_size"] for r in data["imports"]] == [4, 8]
    assert all(r["images"] == 6 and r["error"] is None for r in data["imports"])

    # SimpleScorer has 1 unified variant ('default') computing all 4 metrics.
    assert len(data["scorers"]) == 1
    assert all(r["status"] == "ok" and r["images"] == 6 for r in data["scorers"])
    assert len(data["shared_passes"]) == 1
    assert data["shared_passes"][0]["images"] == 6
    assert data["shared_passes"][0]["error"] is None


def test_benchmark_imports_uses_fresh_db_when_reusing_work_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench = _load_benchmark_module()
    monkeypatch.setattr("takeout_rater.scoring.scorers.clip_backbone.is_available", lambda: False)
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.siglip2_backbone.is_available", lambda: False
    )

    photos_dir = tmp_path / "photos"
    work_dir = tmp_path / "work"
    bench.generate_synthetic_library(photos_dir, count=4, image_size=(128, 128), seed=7, workers=1)

    res1, db1 = bench.benchmark_imports(photos_dir, work_dir, ("torch",), (4,), verbose=False)
    res2, db2 = bench.benchmark_imports(photos_dir, work_dir, ("torch",), (4,), verbose=False)

    assert db1 is not None and db2 is not None
    assert db1 != db2
    assert res1[0].images == 4 and res2[0].images == 4

"""Opt-in 1,000-image throughput benchmark across accelerators and batch sizes.

Run explicitly on a local GPU machine with::

    TAKEOUT_RATER_RUN_BENCHMARK=1 pytest tests/slow/test_benchmark_slow.py -s

Optional environment overrides:
- ``TAKEOUT_RATER_BENCH_IMAGES`` (default ``1000``)
- ``TAKEOUT_RATER_BENCH_JSON`` (optional JSON output path)
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from dataclasses import asdict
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


@pytest.mark.skipif(
    os.environ.get("TAKEOUT_RATER_RUN_BENCHMARK") != "1",
    reason="Set TAKEOUT_RATER_RUN_BENCHMARK=1 to run the full 1,000-image benchmark.",
)
def test_full_1000_image_benchmark(tmp_path: Path) -> None:
    bench = _load_benchmark_module()
    num_images = int(os.environ.get("TAKEOUT_RATER_BENCH_IMAGES", "1000"))
    image_size = bench._parse_image_size(
        os.environ.get("TAKEOUT_RATER_BENCH_IMAGE_SIZE", "4000x3000")
    )

    report = bench.run_benchmark(
        num_images=num_images,
        image_size=image_size,
        work_dir=tmp_path / "bench",
        verbose=True,
    )
    print("\n" + bench.format_report(report))

    json_out = os.environ.get("TAKEOUT_RATER_BENCH_JSON")
    if json_out:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")

    assert report.num_images == num_images
    assert report.imports, "Expected at least one import benchmark row"
    assert any(r.error is None and r.images == num_images for r in report.imports)
    assert report.scorers, "Expected at least one scorer benchmark row"
    assert any(r.status == "ok" and r.images == num_images for r in report.scorers)

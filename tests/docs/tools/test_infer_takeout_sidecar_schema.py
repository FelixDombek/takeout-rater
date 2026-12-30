"""Tests for docs/tools/infer_takeout_sidecar_schema.py."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "docs" / "tools" / "infer_takeout_sidecar_schema.py"
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures" / "takeout_sidecars"


def _load_script() -> ModuleType:
    module_name = "infer_takeout_sidecar_schema"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _run_against_dir(target_dir: Path) -> dict[str, Any]:
    mod = _load_script()
    original_argv = sys.argv
    sys.argv = ["infer_takeout_sidecar_schema.py", str(target_dir)]
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            ret = mod.main()
    finally:
        sys.argv = original_argv
    assert ret == 0, f"Script exited with code {ret}"
    return json.loads(buf.getvalue())


def test_infer_takeout_sidecar_schema_fixtures() -> None:
    fixture_count = len(list(FIXTURES_DIR.glob("*.supplemental-metadata.json")))
    assert fixture_count >= 3

    result = _run_against_dir(FIXTURES_DIR)
    assert result["input"]["ok"] == fixture_count
    assert result["input"]["failed"] == 0

    schema = result["schema"]
    assert "object" in schema["kinds"]

    props = schema["properties"]
    for key in ("title", "creationTime", "url"):
        assert key in props
        assert key in schema["required"]

    creation_time = props["creationTime"]
    assert "object" in creation_time["kinds"]
    assert {"timestamp", "formatted"} <= set(creation_time["properties"])

    for key in ("geoData", "photoTakenTime"):
        assert key in props
        assert key in schema["optional"]


if __name__ == "__main__":
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
        print(f"usage: {Path(__file__).name} <TAKEOUT_DIR>", file=sys.stderr)
        raise SystemExit(1)
    summary = _run_against_dir(Path(sys.argv[1]))
    inp = summary["input"]
    print(f"Processed {inp['files_processed']} files (ok={inp['ok']}, failed={inp['failed']})")
    for name, meta in sorted(summary["schema"].get("properties", {}).items()):
        flag = "required" if name in summary["schema"].get("required", []) else "optional"
        print(f"  {name:<30} [{flag}]  kinds={', '.join(meta.get('kinds', []))}")

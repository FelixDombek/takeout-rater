"""Tests for the DLL load order that ONNX Runtime GPU sessions depend on."""

from __future__ import annotations

import builtins
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from takeout_rater.scoring.scorers import base, trt_utils


def test_torch_is_imported_before_onnxruntime_preloads(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    fake_ort = SimpleNamespace(preload_dlls=lambda: events.append("preload"), __file__=None)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setattr(trt_utils, "_dlls_preloaded", False)
    monkeypatch.setattr(base, "_torchvision_ready", True)
    real_import = builtins.__import__

    def _record(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "torch":
            events.append("torch")
            return SimpleNamespace()
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _record)
    trt_utils.preload_ort_dlls()

    assert events == ["torch", "preload"]

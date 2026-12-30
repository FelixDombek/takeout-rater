"""Tests for the NSFW scorer (freepik_eva02, marqo_384, nudenet_640m)."""

from __future__ import annotations

from pathlib import Path

import pytest

from takeout_rater.scoring.scorers.nsfw import (
    NSFWScorer,
    _freepik_probs_to_metrics,
    _letterbox_rgb,
    _parse_nudenet_output,
)


def test_nsfw_variants_and_memory_estimates() -> None:
    spec = NSFWScorer.spec()
    ids = [v.variant_id for v in spec.variants]
    assert ids == ["freepik_eva02", "marqo_384", "nudenet_640m"]
    assert spec.default_variant_id == "freepik_eva02"
    assert all(m.higher_is_better is False for m in spec.all_metrics())
    for vid in ids:
        assert NSFWScorer.gpu_memory_estimate_mb(vid) > 0


def test_freepik_variant_probs_batch_scoring_and_oom_split(tmp_path: Path) -> None:
    import torch
    from PIL import Image

    # Pure high -> severity 1.0, all cumulative tiers 1.0
    m_high = _freepik_probs_to_metrics([0.0, 0.0, 0.0, 1.0])
    assert m_high == {
        "nsfw": pytest.approx(1.0),
        "nsfw_low": pytest.approx(1.0),
        "nsfw_medium": pytest.approx(1.0),
        "nsfw_high": pytest.approx(1.0),
    }

    # Pure medium -> severity 2/3, medium+ = 1.0, high = 0.0
    m_med = _freepik_probs_to_metrics([0.0, 0.0, 1.0, 0.0])
    assert m_med == {
        "nsfw": pytest.approx(2.0 / 3.0),
        "nsfw_low": pytest.approx(1.0),
        "nsfw_medium": pytest.approx(1.0),
        "nsfw_high": pytest.approx(0.0),
    }

    img1 = tmp_path / "freepik1.jpg"
    img2 = tmp_path / "freepik2.jpg"
    Image.new("RGB", (64, 64), color=(100, 110, 120)).save(img1, "JPEG")
    Image.new("RGB", (64, 64), color=(120, 110, 100)).save(img2, "JPEG")
    missing = tmp_path / "missing.jpg"

    seen_batches: list[int] = []

    class _FakeModel:
        def __call__(self, batch: torch.Tensor) -> object:
            seen_batches.append(batch.shape[0])
            if batch.shape[0] > 1:
                raise RuntimeError("CUDA out of memory")
            # Logits strongly favoring index 2 ("medium")
            return type(
                "Out",
                (),
                {"logits": torch.tensor([[0.0, 0.0, 10.0, 0.0]] * batch.shape[0])},
            )()

    # Default variant is freepik_eva02
    scorer = NSFWScorer()
    assert scorer.variant_id == "freepik_eva02"
    scorer._torch_model = _FakeModel()
    scorer._transform = lambda _img: torch.zeros(3, 16, 16)
    scorer._device = torch.device("cpu")
    scorer._dtype = torch.float32

    out = scorer.score_batch([img1, missing, img2])
    assert len(out) == 3
    assert seen_batches == [2, 1, 1]
    assert out[0]["nsfw_medium"] > 0.99
    assert out[0]["nsfw_high"] < 0.01
    assert out[0]["nsfw"] == pytest.approx(2.0 / 3.0, abs=0.01)
    assert out[1] == {"nsfw": 0.0, "nsfw_low": 0.0, "nsfw_medium": 0.0, "nsfw_high": 0.0}
    assert out[2]["nsfw"] == pytest.approx(2.0 / 3.0, abs=0.01)


def test_marqo_variant_batch_scoring(tmp_path: Path) -> None:
    import torch
    from PIL import Image

    img_path = tmp_path / "marqo.jpg"
    Image.new("RGB", (64, 64), color=(120, 80, 90)).save(img_path, "JPEG")

    class _FakeMarqoModel:
        def __call__(self, batch: torch.Tensor) -> torch.Tensor:
            # Marqo label_names = ["NSFW", "SFW"] -> index 0 is NSFW
            return torch.tensor([[5.0, 0.0]] * batch.shape[0])

    scorer = NSFWScorer(variant_id="marqo_384")
    scorer._torch_model = _FakeMarqoModel()
    scorer._transform = lambda _img: torch.zeros(3, 16, 16)
    scorer._device = torch.device("cpu")
    scorer._dtype = torch.float32
    scorer._marqo_nsfw_index = 0

    out = scorer.score_batch([img_path, tmp_path / "missing.jpg"])
    assert len(out) == 2
    assert out[0]["nsfw"] > 0.99
    assert out[1] == {"nsfw": 0.0}


def test_nudenet_variant_letterbox_and_onnx_scoring(tmp_path: Path) -> None:
    import numpy as np
    from PIL import Image

    # Portrait 100x200 image letterboxes cleanly to (3, 640, 640) in [0, 1]
    arr = _letterbox_rgb(Image.new("RGB", (100, 200), color=(255, 0, 0)), target_size=640)
    assert arr.shape == (3, 640, 640)
    assert arr.dtype == np.float32
    assert 0.0 <= float(arr.min()) <= float(arr.max()) <= 1.0

    # Synthetic YOLOv8 output (1, 22, 10):
    # index 3 (FEMALE_BREAST_EXPOSED) = 0.87, index 16 (FEMALE_BREAST_COVERED) = 0.42,
    # index 1 (FACE_FEMALE, non-NSFW) = 0.99 (must NOT affect explicit/covered scores)
    raw = np.zeros((1, 22, 10), dtype=np.float32)
    raw[0, 4 + 1, 0] = 0.99
    raw[0, 4 + 3, 2] = 0.87
    raw[0, 4 + 16, 5] = 0.42
    expected = [{"nsfw": pytest.approx(0.87), "nsfw_covered": pytest.approx(0.42)}]
    assert _parse_nudenet_output(raw) == expected
    # Transposed layout (1, 10, 22) also handled cleanly
    assert _parse_nudenet_output(np.transpose(raw, (0, 2, 1))) == expected

    # Mocked ONNX session end-to-end (including fixed batch=1 fallback and missing file)
    img_path = tmp_path / "nude.jpg"
    Image.new("RGB", (80, 120), color=(150, 130, 110)).save(img_path, "JPEG")

    class _FakeOrtSession:
        def run(self, _outputs: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            x = next(iter(feed.values()))
            if x.shape[0] > 1:
                raise RuntimeError("fixed batch size 1")
            return [raw]

    scorer = NSFWScorer(variant_id="nudenet_640m")
    scorer._ort_session = _FakeOrtSession()
    scorer._ort_input_name = "images"
    scorer._ort_target_size = 640
    scorer._ort_fixed_batch1 = False

    out = scorer.score_batch([img_path, tmp_path / "missing.jpg", img_path])
    assert len(out) == 3
    assert scorer._ort_fixed_batch1 is True
    assert out[0]["nsfw"] == pytest.approx(0.87)
    assert out[1] == {"nsfw": 0.0, "nsfw_covered": 0.0}
    assert out[2]["nsfw_covered"] == pytest.approx(0.42)

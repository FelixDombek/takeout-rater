"""Tests for the NSFW scorer."""

from __future__ import annotations

import pytest

from takeout_rater.scoring.scorers.base import ScorerSpec
from takeout_rater.scoring.scorers.nsfw import NSFWScorer

# ── spec ─────────────────────────────────────────────────────────────────────


def test_nsfw_scorer_spec_returns_scorer_spec() -> None:
    spec = NSFWScorer.spec()
    assert isinstance(spec, ScorerSpec)


def test_nsfw_scorer_id() -> None:
    assert NSFWScorer.spec().scorer_id == "nsfw"


def test_nsfw_scorer_has_nsfw_metric() -> None:
    spec = NSFWScorer.spec()
    keys = [m.key for m in spec.all_metrics()]
    assert "nsfw" in keys


def test_nsfw_metric_range() -> None:
    spec = NSFWScorer.spec()
    metric = next(m for m in spec.all_metrics() if m.key == "nsfw")
    assert metric.min_value == 0.0
    assert metric.max_value == 1.0


def test_nsfw_metric_lower_is_better() -> None:
    spec = NSFWScorer.spec()
    metric = next(m for m in spec.all_metrics() if m.key == "nsfw")
    assert metric.higher_is_better is False


def test_nsfw_scorer_has_variant() -> None:
    spec = NSFWScorer.spec()
    assert len(spec.variants) >= 1
    assert spec.default_variant_id == "falconsai_vit"


def test_nsfw_scorer_requires_no_extras() -> None:
    spec = NSFWScorer.spec()
    assert spec.requires_extras == ()


# ── is_available ──────────────────────────────────────────────────────────────


def test_nsfw_scorer_is_available_returns_bool() -> None:
    result = NSFWScorer.is_available()
    assert isinstance(result, bool)


# ── score_batch edge cases (no model required) ────────────────────────────────


def test_nsfw_scorer_score_batch_empty_returns_empty() -> None:
    scorer = NSFWScorer()
    # Does not need to load the model for an empty list
    result = scorer.score_batch([])
    assert result == []


# ── integration: score_batch with mocked pipeline ────────────────────────────


def test_nsfw_scorer_score_batch_with_mock_pipeline(tmp_path) -> None:
    """score_batch extracts the 'nsfw' label score from the pipeline output.

    The transformers pipeline is replaced with a lightweight fake so this test
    runs without downloading any model weights.
    """
    from PIL import Image

    img_path = tmp_path / "test.jpg"
    Image.new("RGB", (64, 64), color=(200, 150, 100)).save(img_path, "JPEG")

    scorer = NSFWScorer()

    # Inject a fake pipeline that returns a fixed prediction (no network call).
    # The batched score_batch passes a list of images; return a list-of-lists.
    def fake_pipeline(imgs, batch_size=None):  # type: ignore[no-untyped-def]
        single_result = [{"label": "nsfw", "score": 0.1}, {"label": "normal", "score": 0.9}]
        if isinstance(imgs, list):
            return [single_result for _ in imgs]
        return single_result

    scorer._pipeline = fake_pipeline

    results = scorer.score_batch([img_path])
    assert len(results) == 1
    score = results[0]["nsfw"]
    assert score == pytest.approx(0.1)


def test_nsfw_scorer_has_all_four_variants() -> None:
    spec = NSFWScorer.spec()
    ids = [v.variant_id for v in spec.variants]
    assert ids == ["falconsai_vit", "freepik_eva02", "marqo_384", "nudenet_640m"]
    for vid in ids:
        assert NSFWScorer.gpu_memory_estimate_mb(vid) > 0


def test_freepik_variant_probs_and_batch_scoring(tmp_path) -> None:
    import torch
    from PIL import Image

    from takeout_rater.scoring.scorers.nsfw import _freepik_probs_to_metrics

    # Pure high -> severity 1.0, all cumulative tiers 1.0
    m_high = _freepik_probs_to_metrics([0.0, 0.0, 0.0, 1.0])
    assert m_high["nsfw"] == pytest.approx(1.0)
    assert m_high["nsfw_high"] == pytest.approx(1.0)
    assert m_high["nsfw_medium"] == pytest.approx(1.0)
    assert m_high["nsfw_low"] == pytest.approx(1.0)

    # Pure medium -> severity 2/3, medium+ = 1.0, high = 0.0
    m_med = _freepik_probs_to_metrics([0.0, 0.0, 1.0, 0.0])
    assert m_med["nsfw"] == pytest.approx(2.0 / 3.0)
    assert m_med["nsfw_high"] == pytest.approx(0.0)
    assert m_med["nsfw_medium"] == pytest.approx(1.0)
    assert m_med["nsfw_low"] == pytest.approx(1.0)

    # End-to-end mocked batch scoring
    img_path = tmp_path / "freepik.jpg"
    Image.new("RGB", (64, 64), color=(100, 110, 120)).save(img_path, "JPEG")

    class _FakeModel:
        def __call__(self, batch: torch.Tensor):
            # Logits strongly favoring index 2 ("medium")
            return type(
                "Out",
                (),
                {"logits": torch.tensor([[0.0, 0.0, 10.0, 0.0]] * batch.shape[0])},
            )()

    scorer = NSFWScorer(variant_id="freepik_eva02")
    scorer._torch_model = _FakeModel()
    scorer._transform = lambda _img: torch.zeros(3, 16, 16)
    scorer._device = torch.device("cpu")
    scorer._dtype = torch.float32

    out = scorer.score_batch([img_path])
    assert len(out) == 1
    assert out[0]["nsfw_medium"] > 0.99
    assert out[0]["nsfw_high"] < 0.01
    assert out[0]["nsfw"] == pytest.approx(2.0 / 3.0, abs=0.01)


def test_marqo_variant_batch_scoring(tmp_path) -> None:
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

    out = scorer.score_batch([img_path])
    assert len(out) == 1
    assert out[0]["nsfw"] > 0.99


def test_nudenet_variant_letterbox_and_onnx_scoring(tmp_path) -> None:
    import numpy as np
    from PIL import Image

    from takeout_rater.scoring.scorers.nsfw import _letterbox_rgb, _parse_nudenet_output

    # Portrait 100x200 image letterboxes cleanly to (3, 640, 640) in [0, 1]
    arr = _letterbox_rgb(Image.new("RGB", (100, 200), color=(255, 0, 0)), target_size=640)
    assert arr.shape == (3, 640, 640)
    assert arr.dtype == np.float32
    assert 0.0 <= float(arr.min()) <= float(arr.max()) <= 1.0

    # Synthetic YOLOv8 output (1, 22, 10):
    # index 3 (FEMALE_BREAST_EXPOSED) = 0.87, index 16 (FEMALE_BREAST_COVERED) = 0.42,
    # index 1 (FACE_FEMALE, non-NSFW) = 0.99 (must NOT affect explicit/covered scores!)
    raw = np.zeros((1, 22, 10), dtype=np.float32)
    raw[0, 4 + 1, 0] = 0.99
    raw[0, 4 + 3, 2] = 0.87
    raw[0, 4 + 16, 5] = 0.42
    parsed = _parse_nudenet_output(raw)
    assert parsed == [{"nsfw": pytest.approx(0.87), "nsfw_covered": pytest.approx(0.42)}]

    # Transposed layout (1, 10, 22) also handled cleanly
    parsed_t = _parse_nudenet_output(np.transpose(raw, (0, 2, 1)))
    assert parsed_t == [{"nsfw": pytest.approx(0.87), "nsfw_covered": pytest.approx(0.42)}]

    # Mocked ONNX session end-to-end (including fixed batch=1 fallback)
    img_path = tmp_path / "nude.jpg"
    Image.new("RGB", (80, 120), color=(150, 130, 110)).save(img_path, "JPEG")

    class _FakeOrtSession:
        def run(self, _outputs, feed):
            x = next(iter(feed.values()))
            if x.shape[0] > 1:
                raise RuntimeError("fixed batch size 1")
            return [raw]

    scorer = NSFWScorer(variant_id="nudenet_640m")
    scorer._ort_session = _FakeOrtSession()
    scorer._ort_input_name = "images"
    scorer._ort_target_size = 640
    scorer._ort_fixed_batch1 = False

    out = scorer.score_batch([img_path, img_path])
    assert len(out) == 2
    assert scorer._ort_fixed_batch1 is True
    assert out[0]["nsfw"] == pytest.approx(0.87)
    assert out[1]["nsfw_covered"] == pytest.approx(0.42)

"""Tests for Phase 2 prompt-conditioned AI quality scorers (PickScore, HPSv2.1, ImageReward)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from PIL import Image, PngImagePlugin

from takeout_rater.captioning.prompts import list_promptable_asset_ids
from takeout_rater.db.connection import open_library_db
from takeout_rater.db.queries import get_asset_scores, upsert_asset_captions
from takeout_rater.indexing.run import run_index
from takeout_rater.scoring.pipeline import run_scorer, run_scorer_group
from takeout_rater.scoring.scorers.base import ScorerNotApplicableError
from takeout_rater.scoring.scorers.hpsv2 import HPSv2Scorer
from takeout_rater.scoring.scorers.imagereward import (
    ImageRewardScorer,
    _load_imagereward_weights,
)
from takeout_rater.scoring.scorers.pickscore import PickScoreScorer, _extract_feature_tensor
from takeout_rater.scoring.scorers.registry import list_scorers


@pytest.fixture(autouse=True)
def _disable_embedding_backbones(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("takeout_rater.scoring.scorers.clip_backbone.is_available", lambda: False)
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.clip_backbone.get_clip_model",
        lambda *a, **kw: (_ for _ in ()).throw(ImportError("disabled in test")),
    )
    monkeypatch.setattr(
        "takeout_rater.scoring.scorers.siglip2_backbone.is_available", lambda: False
    )


def _make_jpg(path: Path, color: tuple[int, int, int] = (80, 120, 160)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 24), color).save(path, "JPEG")


def _make_png_with_prompt(path: Path, prompt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("parameters", f"{prompt}\nNegative prompt: blurry\nSteps: 20, Size: 512x512")
    Image.new("RGB", (32, 24), (40, 60, 90)).save(path, "PNG", pnginfo=pnginfo)


def test_ai_quality_scorers_registered_and_spec_valid() -> None:
    registered = list_scorers()
    for cls, sid, metric_key in (
        (PickScoreScorer, "pickscore", "pickscore"),
        (HPSv2Scorer, "hpsv2", "hpsv2"),
        (ImageRewardScorer, "imagereward", "imagereward"),
    ):
        assert cls in registered
        assert cls.requires_prompt is True
        assert cls.uses_shared_decode is True
        spec = cls.spec()
        assert spec.scorer_id == sid
        assert spec.metrics_for_variant(spec.default_variant_id)[0].key == metric_key
        assert cls.gpu_memory_estimate_mb() > 0


def test_pickscore_extract_feature_tensor_handles_transformers_v4_and_v5() -> None:
    raw = [1.0, 2.0]
    assert _extract_feature_tensor(raw) is raw
    wrapped = SimpleNamespace(pooler_output=raw)
    assert _extract_feature_tensor(wrapped) is raw


def test_imagereward_weight_loader_validates_missing_keys() -> None:
    class _FakeMod:
        def __init__(self, missing: list[str] | None = None) -> None:
            self.loaded: dict[str, Any] = {}
            self._missing = missing or []

        def load_state_dict(
            self, sd: dict[str, Any], strict: bool = True
        ) -> tuple[list[str], list]:
            self.loaded = dict(sd)
            return self._missing, []

    with pytest.raises(RuntimeError, match="missing expected"):
        _load_imagereward_weights(_FakeMod(), _FakeMod(), _FakeMod(), {})

    with pytest.raises(RuntimeError, match="missing critical weights"):
        _load_imagereward_weights(
            _FakeMod(),
            _FakeMod(missing=["encoder.layer.0.crossattention.self.query.weight"]),
            _FakeMod(),
            {
                "blip.visual_encoder.norm.weight": 1,
                "blip.text_encoder.embeddings.word_embeddings.weight": 1,
                "mlp.layers.0.weight": 1,
            },
        )

    vis, txt, mlp = (
        _FakeMod(),
        _FakeMod(missing=["embeddings.position_ids", "pooler.dense.weight"]),
        _FakeMod(),
    )
    _load_imagereward_weights(
        vis,
        txt,
        mlp,
        {
            "blip.visual_encoder.norm.weight": 1,
            "blip.text_encoder.embeddings.word_embeddings.weight": 2,
            "mlp.layers.0.weight": 3,
        },
    )
    assert vis.loaded == {"norm.weight": 1}
    assert txt.loaded == {"embeddings.word_embeddings.weight": 2}
    assert mlp.loaded == {"0.weight": 3}


def test_scorers_handle_unreadable_images_in_prompt_batch(tmp_path: Path) -> None:
    good = tmp_path / "good.jpg"
    bad = tmp_path / "missing.jpg"
    _make_jpg(good)

    # PickScore
    ps = PickScoreScorer()
    with (
        patch.object(ps, "_ensure_loaded"),
        patch.object(ps, "_forward_pairs", return_value=[21.5]) as mock_fwd,
    ):
        res = ps.score_batch_with_prompts([good, bad], ["a castle", "missing"])
    assert res == [{"pickscore": 21.5}, {}]
    assert mock_fwd.call_args[0][1] == ["a castle"]

    # HPSv2
    hps = HPSv2Scorer()
    hps._preprocess = lambda img: img
    with (
        patch.object(hps, "_ensure_loaded"),
        patch.object(hps, "_forward_pairs", return_value=[0.295]) as mock_fwd_h,
    ):
        res_h = hps.score_batch_with_prompts([good, bad], ["a forest", "missing"])
    assert res_h == [{"hpsv2": 0.295}, {}]
    assert mock_fwd_h.call_args[0][1] == ["a forest"]

    # ImageReward
    ir = ImageRewardScorer()
    ir._preprocess = lambda img: img
    with (
        patch.object(ir, "_ensure_loaded"),
        patch.object(ir, "_forward_pairs", return_value=[1.42]) as mock_fwd_i,
    ):
        res_i = ir.score_batch_with_prompts([good, bad], ["a portrait", "missing"])
    assert res_i == [{"imagereward": 1.42}, {}]
    assert mock_fwd_i.call_args[0][1] == ["a portrait"]


def test_pipeline_prompt_conditioned_scorers_skip_and_resolve_prompts(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    album = photos / "AI"
    _make_jpg(album / "plain_a.jpg", (100, 100, 100))
    _make_jpg(album / "plain_b.jpg", (120, 140, 160))

    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)
    thumbs_dir = db_root / "takeout-rater" / "thumbs"

    # Without any embedded prompts or captions, running a prompt-conditioned scorer
    # raises ScorerNotApplicableError (both direct run_scorer and single-scorer group).
    ps = PickScoreScorer()
    with pytest.raises(ScorerNotApplicableError, match="Auto-Captioning"):
        run_scorer(conn, ps, thumbs_dir)
    with pytest.raises(ScorerNotApplicableError, match="Auto-Captioning"):
        run_scorer_group(conn, [ps], thumbs_dir)

    # Add an AI PNG with an embedded prompt and caption plain_a.jpg (leaving plain_b uncaptioned).
    _make_png_with_prompt(album / "gen.png", "aetherpunk explorer on misty cliffs")
    run_index(photos, conn, db_root=db_root)
    ids = {
        r["filename"]: int(r["id"])
        for r in conn.execute("SELECT id, filename FROM assets").fetchall()
    }
    upsert_asset_captions(
        conn,
        [
            (
                ids["plain_a.jpg"],
                "a calm wooden bridge over a river",
                "<CAPTION>",
                "florence-community/Florence-2-base",
            )
        ],
    )
    assert list_promptable_asset_ids(conn) == {ids["gen.png"], ids["plain_a.jpg"]}

    seen_prompts: list[str] = []

    def _fake_forward(images: list[Any], prompts: list[str]) -> list[float]:
        seen_prompts.extend(prompts)
        return [22.0 + i for i in range(len(prompts))]

    with (
        patch.object(ps, "_ensure_loaded"),
        patch.object(ps, "_forward_pairs", side_effect=_fake_forward),
    ):
        counts = run_scorer_group(conn, [ps], thumbs_dir, skip_existing=True)

    assert counts == {("pickscore", "v1"): 2}
    assert set(seen_prompts) == {
        "aetherpunk explorer on misty cliffs",
        "a calm wooden bridge over a river",
    }
    assert len(get_asset_scores(conn, ids["gen.png"])) == 1
    assert len(get_asset_scores(conn, ids["plain_a.jpg"])) == 1
    assert get_asset_scores(conn, ids["plain_b.jpg"]) == []

    # Now caption plain_b.jpg and re-run with skip_existing=True: only plain_b is scored!
    upsert_asset_captions(
        conn,
        [
            (
                ids["plain_b.jpg"],
                "a red mountain cabin in snow",
                "<CAPTION>",
                "florence-community/Florence-2-base",
            )
        ],
    )
    seen_prompts.clear()
    with (
        patch.object(ps, "_ensure_loaded"),
        patch.object(ps, "_forward_pairs", side_effect=_fake_forward),
    ):
        scored_new = run_scorer(conn, ps, thumbs_dir, skip_existing=True)

    assert scored_new == 1
    assert seen_prompts == ["a red mountain cabin in snow"]
    assert len(get_asset_scores(conn, ids["plain_b.jpg"])) == 1
    conn.close()


def test_run_all_skips_already_complete_scorers_before_instantiation(tmp_path: Path) -> None:
    import time

    from fastapi.testclient import TestClient

    from takeout_rater.db.queries import upsert_asset_scores
    from takeout_rater.scoring.scorers.base import BaseScorer, MetricSpec, ScorerSpec, VariantSpec
    from takeout_rater.ui.app import create_app

    photos = tmp_path / "photos"
    _make_jpg(photos / "A" / "img1.jpg")
    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)
    aid = int(conn.execute("SELECT id FROM assets").fetchone()[0])

    created_ids: list[str] = []

    class _AlreadyDoneScorer(BaseScorer):
        @classmethod
        def spec(cls) -> ScorerSpec:
            return ScorerSpec(
                scorer_id="done_scorer",
                display_name="Already Done",
                description="",
                version="1",
                variants=(
                    VariantSpec(
                        variant_id="default",
                        display_name="Default",
                        metrics=(MetricSpec(key="score", display_name="Score"),),
                    ),
                ),
            )

        @classmethod
        def is_available(cls) -> bool:
            return True

        @classmethod
        def create(cls, variant_id: str | None = None, **kwargs: Any) -> BaseScorer:
            created_ids.append("done_scorer")
            return cls(variant_id=variant_id)

        def score_batch(self, image_paths: list[Path], *, variant_id: str | None = None):
            return [{"score": 1.0} for _ in image_paths]

    class _PendingScorer(BaseScorer):
        @classmethod
        def spec(cls) -> ScorerSpec:
            return ScorerSpec(
                scorer_id="pending_scorer",
                display_name="Pending",
                description="",
                version="1",
                variants=(
                    VariantSpec(
                        variant_id="default",
                        display_name="Default",
                        metrics=(MetricSpec(key="score", display_name="Score"),),
                    ),
                ),
            )

        @classmethod
        def is_available(cls) -> bool:
            return True

        @classmethod
        def create(cls, variant_id: str | None = None, **kwargs: Any) -> BaseScorer:
            created_ids.append("pending_scorer")
            return cls(variant_id=variant_id)

        def score_batch(self, image_paths: list[Path], *, variant_id: str | None = None):
            return [{"score": 0.75} for _ in image_paths]

    # Mark done_scorer as already complete for all assets.
    upsert_asset_scores(conn, "done_scorer", "default", [(aid, "score", 0.5)], scorer_version="1")

    app = create_app(photos, conn, db_root=db_root)
    client = TestClient(app)

    fake_scorers = [_AlreadyDoneScorer, _PendingScorer]
    with patch(
        "takeout_rater.scoring.scorers.registry.list_scorers",
        side_effect=lambda available_only=False: list(fake_scorers),
    ):
        r = client.post("/api/jobs/score/start", json={"rerun": False})
        assert r.status_code == 200
        st: dict[str, Any] = {}
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            st = client.get("/api/jobs/status?job_type=score").json()
            if not st["running"]:
                break
            time.sleep(0.02)

    assert st.get("error") is None
    assert created_ids == ["pending_scorer"]
    assert st.get("diagnostics", {}).get("score_already_complete") == 1
    assert st.get("diagnostics", {}).get("score_variants_total") == 2
    statuses = st.get("diagnostics", {}).get("scorer_statuses", {})
    assert "already scored" in statuses["done_scorer"]["text"].lower()
    assert statuses["done_scorer"]["kind"] == "ok"
    assert "1 asset" in statuses["pending_scorer"]["text"].lower()
    assert statuses["pending_scorer"]["kind"] == "ok"

    # Single-scorer "Run" on an already-complete scorer skips model instantiation
    # and reports "All assets are already scored." directly on that scorer's status.
    created_ids.clear()
    with patch(
        "takeout_rater.scoring.scorers.registry.list_scorers",
        side_effect=lambda available_only=False: list(fake_scorers),
    ):
        r_single = client.post(
            "/api/jobs/score/start",
            json={"scorer_id": "done_scorer", "variant_id": "default", "rerun": False},
        )
        assert r_single.status_code == 200
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            st_single = client.get("/api/jobs/status?job_type=score").json()
            if not st_single["running"]:
                break
            time.sleep(0.02)

    assert created_ids == []
    assert "already scored" in st_single.get("message", "").lower()
    single_statuses = st_single.get("diagnostics", {}).get("scorer_statuses", {})
    assert "already scored" in single_statuses["done_scorer"]["text"].lower()

    # Running "Run all" again now that both are complete finishes without instantiating either.
    created_ids.clear()
    with patch(
        "takeout_rater.scoring.scorers.registry.list_scorers",
        side_effect=lambda available_only=False: list(fake_scorers),
    ):
        r2 = client.post("/api/jobs/score/start", json={"rerun": False})
        assert r2.status_code == 200
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            st2 = client.get("/api/jobs/status?job_type=score").json()
            if not st2["running"]:
                break
            time.sleep(0.02)

    assert created_ids == []
    assert "already scored" in st2.get("message", "").lower()
    statuses2 = st2.get("diagnostics", {}).get("scorer_statuses", {})
    assert "already scored" in statuses2["done_scorer"]["text"].lower()
    assert "already scored" in statuses2["pending_scorer"]["text"].lower()
    conn.close()


def test_upfront_scorer_statuses_populated_before_model_load(tmp_path: Path) -> None:
    """All included scorers receive their status line before any model loads."""
    import threading
    import time

    from fastapi.testclient import TestClient

    from takeout_rater.db.queries import upsert_asset_scores
    from takeout_rater.scoring.scorers.base import BaseScorer, MetricSpec, ScorerSpec, VariantSpec
    from takeout_rater.ui.app import create_app

    photos = tmp_path / "photos"
    _make_jpg(photos / "A" / "a.jpg", color=(80, 120, 160))
    _make_jpg(photos / "A" / "b.jpg", color=(160, 80, 120))
    db_root = tmp_path / "state"
    conn = open_library_db(db_root)
    run_index(photos, conn, db_root=db_root)
    aids = [int(r[0]) for r in conn.execute("SELECT id FROM assets ORDER BY id").fetchall()]
    assert len(aids) == 2

    # Mark done_scorer as already scored for all assets.
    upsert_asset_scores(
        conn,
        "done_scorer",
        "default",
        [(aids[0], "score", 0.5), (aids[1], "score", 0.6)],
        scorer_version="1",
    )

    entered_create = threading.Event()
    release_create = threading.Event()
    snapshot_during_load: dict[str, Any] = {}

    class _DoneScorer(BaseScorer):
        @classmethod
        def spec(cls) -> ScorerSpec:
            return ScorerSpec(
                scorer_id="done_scorer",
                display_name="Done Scorer",
                version="1",
                description="Already done",
                variants=(
                    VariantSpec(
                        variant_id="default",
                        display_name="Default",
                        metrics=(MetricSpec(key="score", display_name="Score"),),
                    ),
                ),
            )

        @classmethod
        def is_available(cls) -> bool:
            return True

        @classmethod
        def gpu_memory_estimate_mb(cls, variant_id: str | None = None) -> int:
            return 500

        def score_batch(self, image_paths: list[Path], *, variant_id: str | None = None):
            return [{"score": 0.5} for _ in image_paths]

    class _FirstPending(BaseScorer):
        @classmethod
        def spec(cls) -> ScorerSpec:
            return ScorerSpec(
                scorer_id="first_pending",
                display_name="First Pending",
                version="1",
                description="First pending scorer",
                variants=(
                    VariantSpec(
                        variant_id="default",
                        display_name="Default",
                        metrics=(MetricSpec(key="score", display_name="Score"),),
                    ),
                ),
            )

        @classmethod
        def is_available(cls) -> bool:
            return True

        @classmethod
        def gpu_memory_estimate_mb(cls, variant_id: str | None = None) -> int:
            return 500

        @classmethod
        def create(cls, variant_id: str | None = None, **kwargs: Any) -> BaseScorer:
            entered_create.set()
            release_create.wait(timeout=5.0)
            return cls(variant_id=variant_id)

        def score_batch(self, image_paths: list[Path], *, variant_id: str | None = None):
            return [{"score": 0.8} for _ in image_paths]

    class _SecondPending(BaseScorer):
        @classmethod
        def spec(cls) -> ScorerSpec:
            return ScorerSpec(
                scorer_id="second_pending",
                display_name="Second Pending",
                version="1",
                description="Second pending scorer",
                variants=(
                    VariantSpec(
                        variant_id="default",
                        display_name="Default",
                        metrics=(MetricSpec(key="score", display_name="Score"),),
                    ),
                ),
            )

        @classmethod
        def is_available(cls) -> bool:
            return True

        @classmethod
        def gpu_memory_estimate_mb(cls, variant_id: str | None = None) -> int:
            return 500

        def score_batch(self, image_paths: list[Path], *, variant_id: str | None = None):
            return [{"score": 0.9} for _ in image_paths]

    app = create_app(photos, conn, db_root=db_root)
    client = TestClient(app)

    fake_scorers = [_DoneScorer, _FirstPending, _SecondPending]
    with patch(
        "takeout_rater.scoring.scorers.registry.list_scorers",
        side_effect=lambda available_only=False: list(fake_scorers),
    ):
        r = client.post("/api/jobs/score/start", json={"rerun": False})
        assert r.status_code == 200
        assert entered_create.wait(timeout=5.0)

        # While the first pending model is still loading, ALL included scorers
        # already have their status lines populated.
        snapshot_during_load = client.get("/api/jobs/status?job_type=score").json()
        mid_statuses = snapshot_during_load.get("diagnostics", {}).get("scorer_statuses", {})
        assert "already scored" in mid_statuses["done_scorer"]["text"].lower()
        assert mid_statuses["done_scorer"]["kind"] == "ok"
        assert "2 assets" in mid_statuses["first_pending"]["text"].lower()
        assert mid_statuses["first_pending"]["kind"] == "info"
        assert "2 assets" in mid_statuses["second_pending"]["text"].lower()
        assert mid_statuses["second_pending"]["kind"] == "info"
        assert "0\u202f/\u202f2" in snapshot_during_load.get("message", "")

        # Cancel while loading the first pending scorer; queued scorers should
        # clear their "Queued" state to "Cancelled." rather than staying stale.
        client.post("/api/jobs/score/cancel")
        release_create.set()

        st_final: dict[str, Any] = {}
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            st_final = client.get("/api/jobs/status?job_type=score").json()
            if not st_final["running"]:
                break
            time.sleep(0.02)

    final_statuses = st_final.get("diagnostics", {}).get("scorer_statuses", {})
    assert "already scored" in final_statuses["done_scorer"]["text"].lower()
    assert final_statuses["first_pending"]["text"] == "Cancelled."
    assert final_statuses["second_pending"]["text"] == "Cancelled."

    # Single-scorer run only populates the status for the included scorer, not others.
    with patch(
        "takeout_rater.scoring.scorers.registry.list_scorers",
        side_effect=lambda available_only=False: list(fake_scorers),
    ):
        r_one = client.post(
            "/api/jobs/score/start",
            json={"scorer_id": "second_pending", "rerun": False},
        )
        assert r_one.status_code == 200
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            st_one = client.get("/api/jobs/status?job_type=score").json()
            if not st_one["running"]:
                break
            time.sleep(0.02)

    one_statuses = st_one.get("diagnostics", {}).get("scorer_statuses", {})
    assert list(one_statuses.keys()) == ["second_pending"]
    assert "2 assets" in one_statuses["second_pending"]["text"].lower()
    conn.close()

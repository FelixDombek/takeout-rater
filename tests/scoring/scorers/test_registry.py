"""Tests for the scorer registry and the shared BaseScorer contract."""

from __future__ import annotations

import pytest

from takeout_rater.scoring.scorers.base import BaseScorer, LibraryScorer, ScorerSpec
from takeout_rater.scoring.scorers.registry import list_scorers, list_specs


def test_registry_listing_and_specs() -> None:
    all_scorers = list_scorers(available_only=False)
    available = list_scorers(available_only=True)
    specs = list_specs()

    assert isinstance(all_scorers, list)
    assert len(all_scorers) >= 1
    assert set(available).issubset(set(all_scorers))
    assert len(specs) == len(all_scorers)

    scorer_ids = [s.scorer_id for s in specs]
    assert len(scorer_ids) == len(set(scorer_ids)), "Duplicate scorer_id in registry"


@pytest.mark.parametrize(
    "scorer_cls",
    list_scorers(),
    ids=lambda cls: cls.spec().scorer_id,
)
def test_registered_scorer_contract(scorer_cls: type[BaseScorer]) -> None:
    """Every registered scorer satisfies the spec, availability, empty-batch, and close contract."""
    spec = scorer_cls.spec()
    assert isinstance(spec, ScorerSpec)
    assert spec.scorer_id
    assert spec.display_name
    assert spec.version

    assert len(spec.variants) >= 1
    variant_ids = [v.variant_id for v in spec.variants]
    assert len(variant_ids) == len(set(variant_ids)), f"{spec.scorer_id}: duplicate variant_id"
    assert spec.default_variant_id in variant_ids

    all_metrics = spec.all_metrics()
    assert len(all_metrics) >= 1
    for variant in spec.variants:
        assert len(variant.metrics) >= 1
        metric_keys = {m.key for m in variant.metrics}
        if variant.primary_metric_key is not None:
            assert variant.primary_metric_key in metric_keys
        for metric in variant.metrics:
            assert metric.key
            assert metric.display_name
            if metric.min_value is not None and metric.max_value is not None:
                assert metric.min_value < metric.max_value

    assert isinstance(scorer_cls.is_available(), bool)

    scorer = scorer_cls.create()
    if isinstance(scorer, LibraryScorer):
        with pytest.raises(NotImplementedError):
            scorer.score_batch([])
    else:
        assert scorer.score_batch([]) == []

    if hasattr(scorer, "close"):
        scorer.close()

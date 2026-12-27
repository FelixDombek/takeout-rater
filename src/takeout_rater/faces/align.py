"""Compatibility shim for InsightFace's face alignment utility.

scikit-image 0.26 deprecated ``SimilarityTransform.estimate()`` in favour of
``SimilarityTransform.from_estimate()`` (scheduled for removal in 2.2),
causing ``insightface.utils.face_align.estimate_norm`` to emit a
``FutureWarning`` on every face alignment.  Patching ``estimate_norm`` once
eliminates the warning across both our direct calls and InsightFace's internal
calls (e.g. ``arcface_onnx``) while keeping identical output.
"""

from __future__ import annotations

from typing import Any


def patch_insightface_face_align() -> None:
    """Replace InsightFace's deprecated ``SimilarityTransform().estimate()`` call."""
    try:
        from insightface.utils import face_align
        from skimage import transform as trans
    except Exception:  # noqa: BLE001
        return

    if getattr(face_align.estimate_norm, "_takeout_rater_patched", False):
        return
    from_estimate = getattr(trans.SimilarityTransform, "from_estimate", None)
    if from_estimate is None:
        return
    arcface_dst = getattr(face_align, "arcface_dst", None)
    if arcface_dst is None:
        return

    def _estimate_norm(lmk: Any, image_size: int = 112, mode: str = "arcface") -> Any:
        assert lmk.shape == (5, 2)
        assert image_size % 112 == 0 or image_size % 128 == 0
        if image_size % 112 == 0:
            ratio = float(image_size) / 112.0
            diff_x = 0.0
        else:
            ratio = float(image_size) / 128.0
            diff_x = 8.0 * ratio
        dst = arcface_dst * ratio
        dst[:, 0] += diff_x
        tform = from_estimate(lmk, dst)
        return tform.params[0:2, :]

    _estimate_norm._takeout_rater_patched = True  # type: ignore[attr-defined]
    face_align.estimate_norm = _estimate_norm

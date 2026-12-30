"""CLIP-IQA scorer: zero-shot perceptual quality via CLIP text–image similarity.

CLIP-IQA (Wang et al., 2022) scores image quality by measuring the cosine
similarity between an image embedding and two antonym text prompts —
``"Good photo."`` and ``"Bad photo."`` — using a pre-trained CLIP backbone.
The softmax probability assigned to the positive prompt is the quality score.

Because ``open-clip-torch`` is already a core dependency of this project (used
by the aesthetic scorer), this scorer incurs **no additional package download**.
The CLIP ViT-L/14 backbone (~900 MB) is shared with the aesthetic scorer and
cached by ``open_clip`` in the standard Torch hub cache (``~/.cache/torch/hub``).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from takeout_rater.scoring.scorers.base import (
    BaseScorer,
    MetricSpec,
    ScorerSpec,
    VariantSpec,
    _run_pipelined_batches,
    check_scoring_cancelled,
    is_cuda_oom,
    release_cuda_cache,
)
from takeout_rater.scoring.shared_decode import open_rgb

_logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    pass

# ---------------------------------------------------------------------------
# Text prompts used as quality anchors
# ---------------------------------------------------------------------------

#: Positive-quality anchor — the probability assigned to this prompt is the score.
_PROMPT_GOOD = "Good photo."
#: Negative-quality anchor — paired with the positive prompt in a softmax.
_PROMPT_BAD = "Bad photo."

# ---------------------------------------------------------------------------
# CLIP backbone identifier (shared with the aesthetic scorer)
# ---------------------------------------------------------------------------

_CLIP_MODEL_NAME = "ViT-L-14"
_CLIP_PRETRAINED = "openai"
_VARIANT_CLIP = "vit_l14_openai"
_VARIANT_SIGLIP2 = "siglip2_so400m"

#: Number of images to encode in a single GPU forward pass.
#: 64 fits comfortably within the VRAM budget of an 8 GB GPU alongside
#: the ViT-L/14 weights (~900 MB).  Tune down if you hit VRAM OOM errors.
_SCORE_BATCH_SIZE = 64
#: Rows per similarity call when scoring stored embeddings.
_EMBEDDING_BATCH_SIZE = 4096

#: Number of preprocessed batches to keep ready ahead of GPU inference.
_PREFETCH_BATCHES = 2


class CLIPIQAScorer(BaseScorer):
    """Zero-shot perceptual quality scorer using CLIP text–image similarity.

    Computes the cosine similarity between a CLIP image embedding and two text
    prompts ("Good photo." / "Bad photo."), then applies a softmax to obtain
    a quality probability in [0, 1].

    No separate model download is required beyond the CLIP ViT-L/14 backbone
    that is already used by the aesthetic scorer.
    """

    consumes_clip_embeddings = True

    def __init__(self, variant_id: str | None = None, **kwargs: Any) -> None:
        super().__init__(variant_id=variant_id, **kwargs)
        # Lazy-loaded state — populated by _ensure_loaded()
        self._clip_model: Any = None
        self._preprocess: Any = None
        self._text_features: Any = None  # pre-encoded text prompts, shape (2, D), float32
        self._logit_scale: Any = None  # scalar temperature for similarity scaling, float32
        self._device: Any = None
        self._input_dtype: Any = None
        self._trt_session: Any = None

    def embedding_model_key(self) -> str:
        """Return the storage key of the embeddings consumed by this variant."""
        if self.variant_id == _VARIANT_SIGLIP2:
            from takeout_rater.embeddings.search_backbones import SIGLIP2_MODEL_KEY

            return SIGLIP2_MODEL_KEY
        from takeout_rater.db.queries import CLIP_L14_MODEL_KEY

        return CLIP_L14_MODEL_KEY

    def embedding_dim(self) -> int:
        """Return the embedding dimensionality for the active variant."""
        if self.variant_id == _VARIANT_SIGLIP2:
            from takeout_rater.scoring.scorers.siglip2_backbone import SIGLIP2_EMBEDDING_DIM

            return SIGLIP2_EMBEDDING_DIM
        return 768

    # ------------------------------------------------------------------
    # Class-level API
    # ------------------------------------------------------------------

    @classmethod
    def spec(cls) -> ScorerSpec:
        return ScorerSpec(
            scorer_id="clip_iqa",
            display_name="CLIP-IQA Quality",
            description=(
                "Uses CLIP or SigLIP 2 to estimate photo quality without any "
                "task-specific training. It compares each photo against the text prompts "
                "'Good photo.' and 'Bad photo.' and reports how strongly it matches the "
                "good one. No new model is downloaded — it reuses the stored embeddings "
                "from indexing for a very fast comparison."
            ),
            technical_description=(
                "Estimates perceptual image quality via zero-shot text–image cosine "
                "similarity (softmax probability of 'Good photo.' over 'Bad photo.'). "
                "Reuses the stored CLIP ViT-L/14 or SigLIP 2 So400m/16 embeddings from "
                "indexing with no new model download."
            ),
            version="3",
            variants=(
                VariantSpec(
                    variant_id=_VARIANT_CLIP,
                    display_name="CLIP ViT-L/14 (OpenAI)",
                    description=(
                        "Reuses the stored CLIP ViT-L/14 embeddings from indexing "
                        "(no new model download) for a fast zero-shot quality comparison."
                    ),
                    metrics=(
                        MetricSpec(
                            key="clip_quality",
                            display_name="CLIP Quality",
                            description=(
                                "Zero-shot perceptual quality score (0–1, higher is better). "
                                "Derived from stored CLIP ViT-L/14 embeddings."
                            ),
                            min_value=0.0,
                            max_value=1.0,
                            higher_is_better=True,
                        ),
                    ),
                ),
                VariantSpec(
                    variant_id=_VARIANT_SIGLIP2,
                    display_name="SigLIP 2 So400m/16 (full-frame)",
                    description=(
                        "Reuses the stored full-frame SigLIP 2 So400m/16 embeddings from "
                        "indexing (no new model download, no center-crop) for a fast "
                        "zero-shot quality comparison."
                    ),
                    metrics=(
                        MetricSpec(
                            key="clip_quality",
                            display_name="SigLIP 2 Quality",
                            description=(
                                "Zero-shot perceptual quality score (0–1, higher is better). "
                                "Derived from stored full-frame SigLIP 2 embeddings."
                            ),
                            min_value=0.0,
                            max_value=1.0,
                            higher_is_better=True,
                        ),
                    ),
                ),
            ),
            default_variant_id=_VARIANT_CLIP,
            requires_extras=(),
        )

    @classmethod
    def gpu_memory_estimate_mb(cls, variant_id: str | None = None) -> int:
        if variant_id == _VARIANT_SIGLIP2:
            # SigLIP 2 so400m singleton (~2.26 GiB resident, ~2.55 GiB peak).
            return 2600
        # CLIP ViT-L/14 singleton (shared with LAION; ~1.7 GiB resident, ~2.38 GiB peak).
        return 2400

    @classmethod
    def gpu_memory_share_key(cls, variant_id: str | None = None) -> str | None:
        if variant_id == _VARIANT_SIGLIP2:
            return "siglip2-so400m"
        return "clip-vit-l-14"

    @classmethod
    def is_available(cls) -> bool:
        """Return ``True`` when CLIP dependencies are installed."""
        from takeout_rater.scoring.scorers.base import modules_available

        return modules_available("open_clip", "PIL", "torch")

    # ------------------------------------------------------------------
    # Lazy model loading
    # ------------------------------------------------------------------

    def _ensure_loaded(self) -> None:
        """Load the CLIP or SigLIP 2 backbone and pre-encode the quality text prompts.

        The text features for "Good photo." / "Bad photo." are encoded once
        here and cached on ``self._text_features`` for all subsequent calls.
        """
        if self._clip_model is not None:
            return

        import torch

        if self.variant_id == _VARIANT_SIGLIP2:
            from takeout_rater.scoring.scorers.siglip2_backbone import (
                get_siglip2_model,
                get_siglip2_trt_session,
            )

            model, preprocess, tokenizer, device = get_siglip2_model()
            trt_bundle = get_siglip2_trt_session(max_batch_size=_SCORE_BATCH_SIZE)
            self._trt_session = trt_bundle[0] if trt_bundle is not None else None
        else:
            from takeout_rater.scoring.scorers.clip_backbone import (
                get_clip_model,
                preprocess_clip_image_fast,
            )

            model, _preprocess, tokenizer, device = get_clip_model()
            # Same resize/crop/normalise as the importer that fills clip_embeddings,
            # so scores from images and from stored embeddings agree.
            preprocess = preprocess_clip_image_fast
            self._trt_session = None

        tokens = tokenizer([_PROMPT_GOOD, _PROMPT_BAD]).to(device)
        with torch.no_grad():
            text_features = model.encode_text(tokens).float()
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        try:
            input_dtype = next(model.parameters()).dtype
        except (StopIteration, AttributeError):
            input_dtype = torch.float32

        self._device = device
        self._clip_model = model
        self._preprocess = preprocess
        self._input_dtype = input_dtype
        self._text_features = text_features  # shape (2, D), float32
        # Learned temperature: multiplying similarities by logit_scale
        # before softmax separates "Good photo" vs "Bad photo" probabilities
        # into a meaningful range instead of collapsing near 0.5.
        # (For SigLIP 2, the additive logit_bias cancels out in 2-class softmax.)
        if hasattr(model, "logit_scale"):
            self._logit_scale = model.logit_scale.exp().detach().float()
        else:
            self._logit_scale = torch.tensor(100.0, device=device, dtype=torch.float32)

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _probabilities(self, img_features: Any) -> list[float]:
        """Return P("Good photo.") for L2-normalised image features ``(N, D)``."""
        import torch

        # sims: (N, 2) — column 0 = "Good photo.", column 1 = "Bad photo."
        sims = self._logit_scale * (img_features.float() @ self._text_features.T)
        probs = torch.softmax(sims, dim=-1)  # (N, 2)
        return [max(0.0, min(1.0, float(v))) for v in probs[:, 0].tolist()]

    def _encode_image_batch(self, batch: Any) -> Any:
        """Encode a preprocessed ``(N, 3, H, W)`` batch to L2-normalised float32 features."""
        import torch

        if self._trt_session is not None and self.variant_id == _VARIANT_SIGLIP2:
            from takeout_rater.scoring.scorers.siglip2_backbone import (
                SIGLIP2_IMAGE_INPUT_NAME,
                SIGLIP2_IMAGE_OUTPUT_NAME,
            )
            from takeout_rater.scoring.scorers.trt_utils import run_trt_session

            batch_t = batch.float()
            if torch.cuda.is_available():
                batch_t = batch_t.pin_memory().to("cuda", non_blocking=True)
            out = run_trt_session(
                self._trt_session,
                SIGLIP2_IMAGE_INPUT_NAME,
                SIGLIP2_IMAGE_OUTPUT_NAME,
                batch_t,
            )
            img_features = torch.as_tensor(out, device=self._device, dtype=torch.float32)
            return img_features / img_features.norm(dim=-1, keepdim=True).clamp(min=1e-12)

        batch_dev = batch.to(device=self._device, dtype=self._input_dtype)
        with torch.no_grad():
            img_features = self._clip_model.encode_image(batch_dev).float()
            return img_features / img_features.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    def score_clip_embeddings(self, embeddings: Any) -> list[dict[str, float]]:
        """Score from stored, L2-normalised image embeddings (CLIP or SigLIP 2).

        CLIP-IQA is two dot products and a softmax on the image embedding,
        so when embeddings are stored no image is decoded and the vision tower
        never runs.
        """
        if len(embeddings) == 0:
            return []

        import torch

        self._ensure_loaded()
        results: list[dict[str, float]] = []
        for start in range(0, len(embeddings), _EMBEDDING_BATCH_SIZE):
            check_scoring_cancelled()
            chunk = torch.as_tensor(embeddings[start : start + _EMBEDDING_BATCH_SIZE])
            with torch.no_grad():
                feats = chunk.to(device=self._device, dtype=torch.float32)
                results.extend({"clip_quality": p} for p in self._probabilities(feats))
        return results

    def score_batch(
        self,
        image_paths: list[Path],
        *,
        variant_id: str | None = None,
    ) -> list[dict[str, float]]:
        """Score a batch of images for perceptual quality using CLIP-IQA.

        Images are processed in chunks of :data:`_SCORE_BATCH_SIZE` so that
        each chunk is forwarded through CLIP ViT-L/14 in a single GPU pass,
        making full use of hardware parallelism.

        CPU preprocessing (PIL decode + CLIP transforms) and GPU inference are
        **pipelined**: while the GPU processes chunk N, a background thread
        preprocesses chunk N+1 so that neither device sits idle waiting for
        the other.

        Within each chunk, images that fail to open are skipped and receive a
        score of ``0.0``.  If the whole-chunk forward pass raises
        ``RuntimeError`` (e.g. VRAM OOM), the chunk falls back to per-image
        scoring so that a single failure never silently zeros an entire batch.

        Args:
            image_paths: Absolute paths to image files.
            variant_id: Ignored; only one variant exists.

        Returns:
            List (same length as *image_paths*) of dicts with key
            ``"clip_quality"`` → float in ``[0.0, 1.0]``.
        """
        if not image_paths:
            return []

        import torch

        self._ensure_loaded()

        chunks = [
            image_paths[start : start + _SCORE_BATCH_SIZE]
            for start in range(0, len(image_paths), _SCORE_BATCH_SIZE)
        ]

        def _preprocess(chunk: list[Path]) -> tuple[list[Any], set[int]]:
            tensors: list[Any] = []
            failed: set[int] = set()
            for i, path in enumerate(chunk):
                check_scoring_cancelled()
                try:
                    img = open_rgb(path)
                    tensors.append(self._preprocess(img))
                except (OSError, ValueError):
                    failed.add(i)
                    tensors.append(None)
            return tensors, failed

        def _infer(
            tensors: list[Any], failed: set[int], chunk: list[Path]
        ) -> list[dict[str, float]]:
            valid_indices = [i for i, t in enumerate(tensors) if t is not None]
            sub_scores = [0.0] * len(chunk)

            def _score_indices(indices: list[int]) -> None:
                check_scoring_cancelled()
                oom = False
                batch: Any = None
                img_features: Any = None
                try:
                    batch = torch.stack([tensors[i] for i in indices])
                    img_features = self._encode_image_batch(batch)
                    quality_values = self._probabilities(img_features)
                    for j, idx in enumerate(indices):
                        sub_scores[idx] = quality_values[j]
                except RuntimeError as exc:
                    if is_cuda_oom(exc):
                        if len(indices) > 1:
                            oom = True
                        else:
                            release_cuda_cache()
                            _logger.error(
                                "CLIP-IQA %r hit CUDA OOM on single image %s: %s",
                                self.variant_id,
                                chunk[indices[0]],
                                exc,
                            )
                            raise
                    else:
                        _logger.error(
                            "CLIP-IQA %r inference failed on %d image(s) (first: %s): %s",
                            self.variant_id,
                            len(indices),
                            chunk[indices[0]],
                            exc,
                        )
                        raise
                finally:
                    del batch, img_features

                if oom:
                    release_cuda_cache()
                    mid = len(indices) // 2
                    _logger.warning(
                        "CLIP-IQA %r hit CUDA OOM on batch of %d; splitting into %d + %d",
                        self.variant_id,
                        len(indices),
                        mid,
                        len(indices) - mid,
                    )
                    _score_indices(indices[:mid])
                    _score_indices(indices[mid:])

            if valid_indices:
                _score_indices(valid_indices)

            return [{"clip_quality": s} for s in sub_scores]

        return _run_pipelined_batches(chunks, _preprocess, _infer, prefetch=_PREFETCH_BATCHES)

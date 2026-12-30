"""LAION Aesthetic Predictor v2 scorer.

This scorer uses the LAION aesthetic predictor MLP on top of OpenAI CLIP
ViT-L/14 image embeddings to predict a visual-quality score on a 0–10 scale.

Higher scores indicate images that a crowd of annotators would rate as more
aesthetically pleasing.  The model was trained on a combination of LAION,
SAC, and AVA datasets.

The CLIP backbone (~900 MB) is downloaded from OpenAI on first use and cached
by ``open_clip`` in the standard Torch hub cache (``~/.cache/torch/hub``).
The MLP weights (~4 MB) are downloaded from the HuggingFace Hub and cached by
``huggingface_hub`` (``~/.cache/huggingface``).
"""

from __future__ import annotations

import logging
import os
import queue
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

from takeout_rater.scoring.scorers.base import (
    BaseScorer,
    MetricSpec,
    ScorerSpec,
    ScoringCancelled,
    VariantSpec,
    _current_cancel_check,
    check_scoring_cancelled,
    is_cuda_oom,
    release_cuda_cache,
    scoring_cancel_scope,
)
from takeout_rater.scoring.shared_decode import open_rgb

_logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import torch

# ---------------------------------------------------------------------------
# Model identifiers
# ---------------------------------------------------------------------------

#: HuggingFace repos containing the MLP weights (first accessible one wins).
#:
#: The original LAION repo was removed, so we try open mirrors first and fall
#: back to the historic location for anyone who still has access.
_HF_REPO_FALLBACKS = (
    "camenduru/improved-aesthetic-predictor",
    "ttj/sac-logos-ava1-l14-linearMSE",
    "LAION-AI/aesthetic-predictor",
)
#: Filename of the MLP checkpoint inside the repo (trained with MSE loss on
#: CLIP ViT-L/14 embeddings).
_HF_FILENAME = "sac+logos+ava1-l14-linearMSE.pth"

#: CLIP model architecture used to extract image embeddings.
_CLIP_MODEL_NAME = "ViT-L-14"
#: Which pre-trained weights to use for the CLIP backbone.
_CLIP_PRETRAINED = "openai"
#: Embedding dimension produced by ViT-L/14.
_EMBEDDING_DIM = 768
#: Number of preprocessed batches to keep ready ahead of GPU inference.
#: Higher values use more CPU memory but keep the GPU better fed.
_PREFETCH_BATCHES = 2
#: 64 is well within the VRAM budget of an 8 GB GPU (CLIP ViT-L/14 uses ~1.8 GB,
#: leaving ample headroom).  Tune down if you hit VRAM OOM errors.
_SCORE_BATCH_SIZE = 64
#: Rows per MLP call when scoring stored embeddings (no images involved).
_EMBEDDING_BATCH_SIZE = 4096


# ---------------------------------------------------------------------------
# MLP architecture (must match the saved checkpoint)
# ---------------------------------------------------------------------------


def _build_mlp(input_dim: int) -> torch.nn.Module:
    """Return the MLP architecture used by the LAION aesthetic predictor.

    The architecture is a 5-layer MLP with dropout, matching the checkpoint
    published as ``sac+logos+ava1-l14-linearMSE.pth`` on HuggingFace mirrors.

    The checkpoint stores weights under a ``layers`` submodule (e.g.
    ``layers.0.weight``), so the returned module wraps the ``nn.Sequential``
    in a container class that exposes it as ``self.layers``.

    Args:
        input_dim: Size of the input embedding (768 for ViT-L/14).

    Returns:
        An uninitialised ``MLP`` module whose ``layers`` attribute holds the
        ``nn.Sequential`` stack.
    """
    import torch.nn as nn

    class MLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(input_dim, 1024),
                nn.Dropout(0.2),
                nn.Linear(1024, 128),
                nn.Dropout(0.2),
                nn.Linear(128, 64),
                nn.Dropout(0.1),
                nn.Linear(64, 16),
                nn.Linear(16, 1),
            )

        def forward(self, x):  # type: ignore[override]
            return self.layers(x)

    return MLP()


# ---------------------------------------------------------------------------
# Scorer class
# ---------------------------------------------------------------------------


class AestheticScorer(BaseScorer):
    """LAION Aesthetic Predictor v2 — predicts image aesthetic quality (0–10).

    The scorer is a two-stage pipeline:

    1. **CLIP ViT-L/14** extracts a 768-dimensional image embedding.
    2. A **5-layer MLP** maps that embedding to a single float in [0, 10].

    Both components are loaded lazily on the first call to
    :meth:`score_batch` so that startup cost is zero when the scorer is
    not used.

    This scorer is only available when the ``aesthetic`` extra is installed::

        pip install takeout-rater[aesthetic]
    """

    consumes_clip_embeddings = True

    def __init__(self, variant_id: str | None = None, **kwargs: Any) -> None:
        super().__init__(variant_id=variant_id, **kwargs)
        # Lazy-loaded state — populated by _ensure_loaded()
        self._clip_model: Any = None
        self._preprocess: Any = None
        self._mlp: Any = None
        self._device: Any = None

    # ------------------------------------------------------------------
    # Class-level API
    # ------------------------------------------------------------------

    @classmethod
    def spec(cls) -> ScorerSpec:
        return ScorerSpec(
            scorer_id="aesthetic",
            display_name="Aesthetic Score",
            description=(
                "Predicts how aesthetically pleasing a photo looks to human viewers, "
                "using a lightweight MLP head trained on crowd-sourced ratings from the "
                "AVA photo competition. Higher scores indicate compositions, lighting, "
                "and colour balance that people tend to rate highly. Reuses the stored "
                "CLIP embeddings from indexing (no CLIP model download needed; only a "
                "tiny ~4 MB head) for fast scoring."
            ),
            technical_description=(
                "Predicts the aesthetic quality of an image using the LAION Aesthetic "
                "Predictor v2. Runs a small 5-layer MLP (~4 MB) directly on the stored "
                "CLIP ViT-L/14 embeddings from indexing (no vision forward pass needed). "
                "Trained on LAION, SAC, and AVA datasets; scores range from 0 (poor) to "
                "10 (excellent)."
            ),
            version="2",
            variants=(
                VariantSpec(
                    variant_id="laion_v2",
                    display_name="LAION Aesthetic v2",
                    description=(
                        "MLP head trained on LAION, SAC, and AVA datasets "
                        "(sac+logos+ava1-l14-linearMSE). Reuses stored CLIP ViT-L/14 "
                        "embeddings from indexing for fast scoring."
                    ),
                    metrics=(
                        MetricSpec(
                            key="aesthetic",
                            display_name="Aesthetic",
                            description=(
                                "Predicted aesthetic quality score (0–10, higher is better). "
                                "Scores above 6 are generally considered visually pleasing."
                            ),
                            min_value=0.0,
                            max_value=10.0,
                            higher_is_better=True,
                        ),
                    ),
                ),
            ),
            default_variant_id="laion_v2",
            requires_extras=(),
        )

    @classmethod
    def gpu_memory_estimate_mb(cls, variant_id: str | None = None) -> int:
        # CLIP ViT-L/14 (shared with CLIP-IQA) plus the tiny MLP (~1.7 GiB
        # resident weights, ~2.38 GiB peak at batch size 64).
        return 2400

    @classmethod
    def gpu_memory_share_key(cls, variant_id: str | None = None) -> str | None:
        return "clip-vit-l-14"

    @classmethod
    def is_available(cls) -> bool:
        """Return ``True`` when required runtime dependencies are installed."""
        from takeout_rater.scoring.scorers.base import modules_available

        return modules_available("huggingface_hub", "open_clip", "PIL", "torch")

    # ------------------------------------------------------------------
    # Lazy model loading
    # ------------------------------------------------------------------

    @staticmethod
    def _hf_repo_candidates() -> tuple[str, ...]:
        """Return ordered HuggingFace repo candidates for the aesthetic MLP.

        Users can override the first candidate via ``TAKEOUT_RATER_AESTHETIC_REPO``.
        """
        env_repo = os.getenv("TAKEOUT_RATER_AESTHETIC_REPO")
        repos = [env_repo] if env_repo else []
        repos.extend(_HF_REPO_FALLBACKS)
        # Preserve order while removing duplicates
        seen: set[str] = set()
        ordered: list[str] = []
        for repo in repos:
            if repo not in seen:
                seen.add(repo)
                ordered.append(repo)
        return tuple(ordered)

    @classmethod
    def _download_mlp_weights(cls) -> Path:
        """Download the aesthetic MLP weights from the first reachable repo."""
        from huggingface_hub import hf_hub_download

        errors: list[Exception] = []
        for repo_id in cls._hf_repo_candidates():
            try:
                return Path(hf_hub_download(repo_id=repo_id, filename=_HF_FILENAME))
            except Exception as exc:  # pragma: no cover - repr is surfaced below
                errors.append(exc)
                continue

        if errors:
            # Raise the last error to preserve the most relevant traceback while
            # still surfacing that all candidates were attempted.
            raise errors[-1]

        raise RuntimeError("No HuggingFace repo candidates configured for aesthetic MLP download.")

    def _ensure_loaded(self) -> None:
        """Load the CLIP backbone and aesthetic MLP on first call (lazy init).

        Downloads model weights to the standard cache directories if not
        already present:
        - CLIP weights → ``~/.cache/torch/hub`` (managed by ``open_clip``)
        - MLP weights  → ``~/.cache/huggingface`` (managed by ``huggingface_hub``)
        """
        if (
            self._clip_model is not None
            and self._preprocess is not None
            and self._mlp is not None
            and self._device is not None
        ):
            return  # already loaded

        from takeout_rater.scoring.scorers.clip_backbone import (
            get_clip_model,
            preprocess_clip_image_fast,
        )

        clip_model, _preprocess, _tokenizer, device = get_clip_model()
        self._ensure_mlp(device)
        self._clip_model = clip_model
        # Same resize/crop/normalise as the importer that fills clip_embeddings,
        # so scores from images and from stored embeddings agree.
        self._preprocess = preprocess_clip_image_fast

    def _ensure_mlp(self, device: Any = None) -> None:
        """Load only the aesthetic MLP (enough for stored CLIP embeddings).

        Scoring from ``clip_embeddings`` never needs the ~900 MB CLIP
        backbone, so it is not loaded here.
        """
        if self._mlp is not None and self._device is not None:
            return

        import torch

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Download and load the aesthetic MLP weights
        weights_path = self._download_mlp_weights()
        mlp = _build_mlp(_EMBEDDING_DIM)
        state_dict = torch.load(weights_path, map_location=device, weights_only=True)
        mlp.load_state_dict(state_dict)
        mlp.eval()
        mlp.to(device)

        self._device = device
        self._mlp = mlp

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _preprocess_batch(self, chunk: list[Path]) -> tuple[Any, set[int]]:
        """Load and preprocess a chunk of images on the CPU.

        Args:
            chunk: Paths to the images in this chunk.

        Returns:
            A tuple ``(tensor, failed_indices)`` where *tensor* is a stacked
            ``torch.Tensor`` of shape ``(n, 3, 224, 224)`` on CPU and
            *failed_indices* is a ``set[int]`` of positions within *chunk*
            where image loading failed (``OSError``, ``ValueError``).
        """
        import torch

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

        valid_shape = next((t.shape for t in tensors if t is not None), None)
        if valid_shape is None:
            # Every image in this chunk failed — return a dummy tensor.
            return torch.zeros(len(chunk), 3, 224, 224), failed

        padded: list[Any] = [t if t is not None else torch.zeros(valid_shape) for t in tensors]
        return torch.stack(padded), failed

    def score_clip_embeddings(self, embeddings: Any) -> list[dict[str, float]]:
        """Score from stored, L2-normalised CLIP ViT-L/14 embeddings.

        This is the same MLP step as :meth:`score_batch`, minus decoding and
        the CLIP forward pass: the importer already stored exactly this
        normalised 768-d vector in ``clip_embeddings``.
        """
        if len(embeddings) == 0:
            return []

        import torch

        self._ensure_mlp()
        results: list[dict[str, float]] = []
        for start in range(0, len(embeddings), _EMBEDDING_BATCH_SIZE):
            check_scoring_cancelled()
            chunk = torch.as_tensor(embeddings[start : start + _EMBEDDING_BATCH_SIZE])
            with torch.no_grad():
                raw_scores = self._mlp(chunk.float().to(self._device)).reshape(-1).tolist()
            results.extend({"aesthetic": max(0.0, min(10.0, float(raw)))} for raw in raw_scores)
        return results

    def score_batch(
        self,
        image_paths: list[Path],
        *,
        variant_id: str | None = None,
    ) -> list[dict[str, float]]:
        """Score a batch of images for aesthetic quality.

        Images are processed in chunks of :data:`_SCORE_BATCH_SIZE` so that
        each chunk is forwarded through CLIP and the aesthetic MLP in a single
        GPU pass, making full use of hardware parallelism.

        CPU preprocessing (PIL decode + CLIP transforms) and GPU inference are
        **pipelined**: while the GPU processes chunk N, a background thread
        preprocesses chunk N+1 so that neither device sits idle waiting for
        the other.

        If a file cannot be opened (``OSError``, ``ValueError``), a zero tensor
        placeholder keeps the batch shape intact and the score defaults to
        ``0.0``.  If a whole-chunk forward pass raises ``RuntimeError`` (e.g.
        VRAM OOM), the chunk falls back to per-image scoring so that a single
        failure never silently zeros out an entire batch.

        Args:
            image_paths: Paths to image files.  Thumbnails (512 px) work well
                and are much faster to load than full-resolution originals.
            variant_id: Ignored; only one variant exists.

        Returns:
            A list (same length as *image_paths*) of dicts with a single key
            ``"aesthetic"`` → float in ``[0.0, 10.0]``.
        """
        if not image_paths:
            return []

        import torch

        self._ensure_loaded()

        chunks = [
            image_paths[start : start + _SCORE_BATCH_SIZE]
            for start in range(0, len(image_paths), _SCORE_BATCH_SIZE)
        ]

        # Use a cancel event so the background thread exits cleanly if the
        # main thread raises before draining the queue.
        cancel = threading.Event()
        outer_cancel_check = _current_cancel_check()

        def _is_cancelled() -> bool:
            return cancel.is_set() or (outer_cancel_check is not None and outer_cancel_check())

        prefetch_queue: queue.Queue[tuple[Any, set[int], list[Path]] | None] = queue.Queue(
            maxsize=_PREFETCH_BATCHES
        )

        def _producer() -> None:
            try:
                with scoring_cancel_scope(_is_cancelled):
                    for chunk in chunks:
                        if _is_cancelled():
                            return
                        try:
                            tensor, failed = self._preprocess_batch(chunk)
                        except ScoringCancelled:
                            return
                        # Block on a full queue, but bail out if cancelled.
                        while True:
                            if _is_cancelled():
                                return
                            try:
                                prefetch_queue.put((tensor, failed, chunk), timeout=0.1)
                                break
                            except queue.Full:
                                if _is_cancelled():
                                    return
            finally:
                while True:
                    try:
                        prefetch_queue.put(
                            None, timeout=0.1
                        )  # sentinel — always placed so consumer unblocks
                        break
                    except queue.Full:
                        if cancel.is_set():
                            break

        producer = threading.Thread(target=_producer, daemon=True)
        producer.start()

        def _score_indices(
            indices: list[int],
            batch_tensor: Any,
            chunk: list[Path],
            sub_scores: list[float],
        ) -> None:
            check_scoring_cancelled()
            oom = False
            batch: Any = None
            embedding: Any = None
            try:
                batch = batch_tensor[indices].to(self._device)
                with torch.no_grad():
                    embedding = self._clip_model.encode_image(batch)
                    embedding = embedding / embedding.norm(dim=-1, keepdim=True)
                    raw_scores: list[float] = self._mlp(embedding.float()).reshape(-1).tolist()
                for j, idx in enumerate(indices):
                    sub_scores[idx] = max(0.0, min(10.0, float(raw_scores[j])))
            except RuntimeError as exc:
                if is_cuda_oom(exc):
                    if len(indices) > 1:
                        oom = True
                    else:
                        release_cuda_cache()
                        _logger.error(
                            "LAION aesthetic scorer hit CUDA OOM on single image %s: %s",
                            chunk[indices[0]],
                            exc,
                        )
                        raise
                else:
                    _logger.error(
                        "LAION aesthetic scorer inference failed on %d image(s) (first: %s): %s",
                        len(indices),
                        chunk[indices[0]],
                        exc,
                    )
                    raise
            finally:
                del batch, embedding

            if oom:
                release_cuda_cache()
                mid = len(indices) // 2
                _logger.warning(
                    "LAION aesthetic scorer hit CUDA OOM on batch of %d; splitting into %d + %d",
                    len(indices),
                    mid,
                    len(indices) - mid,
                )
                _score_indices(indices[:mid], batch_tensor, chunk, sub_scores)
                _score_indices(indices[mid:], batch_tensor, chunk, sub_scores)

        results: list[dict[str, float]] = []
        try:
            while True:
                if _is_cancelled():
                    raise ScoringCancelled
                try:
                    item = prefetch_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is None:
                    break
                if _is_cancelled():
                    raise ScoringCancelled
                tensor, failed, chunk = item

                # All-failed shortcut — no forward pass needed.
                if len(failed) == len(chunk):
                    results.extend({"aesthetic": 0.0} for _ in chunk)
                    continue

                sub_scores = [0.0] * len(chunk)
                valid_indices = [i for i in range(len(chunk)) if i not in failed]
                _score_indices(valid_indices, tensor, chunk, sub_scores)
                results.extend({"aesthetic": s} for s in sub_scores)
            if _is_cancelled():
                raise ScoringCancelled
        except BaseException:
            cancel.set()
            # Drain the queue so the producer thread isn't blocked on a put(),
            # allowing it to observe the cancel event and exit promptly.
            try:
                while True:
                    prefetch_queue.get_nowait()
            except queue.Empty:
                pass
            raise
        finally:
            producer.join()

        return results

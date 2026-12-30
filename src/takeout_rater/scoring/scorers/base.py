"""Scorer base types: MetricSpec, VariantSpec, ScorerSpec, and BaseScorer."""

from __future__ import annotations

import contextlib
import importlib.util
import queue
import sys
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class ScoringCancelled(Exception):
    """Raised internally when a scoring run is cancelled mid-batch."""


_cancel_local = threading.local()
_ml_import_lock = threading.RLock()
_torchvision_ready = False


@contextlib.contextmanager
def ml_import_lock() -> Iterator[None]:
    """Serialize lazy ML library imports across threads to prevent import deadlocks.

    Libraries such as ``torchvision``, ``huggingface_hub``, ``timm``,
    ``open_clip``, and ``transformers`` contain submodule import cycles that
    can trigger Python ``_ModuleLock`` AB-BA deadlocks when two threads perform
    first-time imports concurrently (e.g. a search request loading CLIP while a
    scoring job loads a ``timm`` / ``transformers`` model).

    Holding this process-wide lock around lazy ML ``import`` statements—and
    ensuring top-level ``torchvision`` initializes first—prevents those races
    while adding negligible overhead once modules are cached in ``sys.modules``.
    """
    global _torchvision_ready  # noqa: PLW0603
    with _ml_import_lock:
        if not _torchvision_ready:
            with contextlib.suppress(ImportError):
                import torchvision  # noqa: F401
            _torchvision_ready = True
        yield


@contextlib.contextmanager
def scoring_cancel_scope(cancel_check: Callable[[], bool] | None) -> Iterator[None]:
    """Bind *cancel_check* to the current thread for mid-batch cancellation."""
    previous = getattr(_cancel_local, "cancel_check", None)
    _cancel_local.cancel_check = cancel_check
    try:
        yield
    finally:
        if previous is None:
            with contextlib.suppress(AttributeError):
                del _cancel_local.cancel_check
        else:
            _cancel_local.cancel_check = previous


def _current_cancel_check() -> Callable[[], bool] | None:
    return getattr(_cancel_local, "cancel_check", None)


def is_scoring_cancelled() -> bool:
    """Return ``True`` if the active scoring job on this thread was cancelled."""
    check = _current_cancel_check()
    return bool(check is not None and check())


def check_scoring_cancelled() -> None:
    """Raise :exc:`ScoringCancelled` if the active scoring job was cancelled."""
    if is_scoring_cancelled():
        raise ScoringCancelled


@dataclass(frozen=True)
class MetricSpec:
    """Describes one metric output produced by a scorer.

    Attributes:
        key: Machine-readable identifier stored in the DB (e.g. ``"aesthetic"``).
        display_name: Human-readable label shown in the UI.
        description: Short explanation of what the metric measures.
        min_value: Theoretical minimum (used for UI range sliders).
        max_value: Theoretical maximum (used for UI range sliders).
        higher_is_better: Whether larger values are considered better.
    """

    key: str
    display_name: str
    description: str = ""
    min_value: float = 0.0
    max_value: float = 1.0
    higher_is_better: bool = True


@dataclass(frozen=True)
class VariantSpec:
    """Describes one model/algorithm variant of a scorer.

    Different variants produce scores that are *not* directly comparable to
    each other, so each is stored under its own ``variant_id``.

    Attributes:
        variant_id: Stable identifier stored in ``asset_scores`` (e.g. ``"laion_v2"``).
        display_name: Human-readable label for the UI.
        description: Short explanation of what distinguishes this variant.
        primary_metric_key: The metric key used to determine whether an asset
            has already been scored by this variant.  When ``None`` (default),
            the pipeline falls back to the first key in :attr:`metrics`.
        metrics: Ordered list of metrics produced by this variant.  Keeping
            metrics on the variant makes the persisted hierarchy explicit:
            scorer -> variant -> metric.
    """

    variant_id: str
    display_name: str
    description: str = ""
    primary_metric_key: str | None = None
    metrics: tuple[MetricSpec, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ScorerSpec:
    """Full static description of a scorer: its identity, metrics, and variants.

    Attributes:
        scorer_id: Stable machine-readable identifier (e.g. ``"aesthetic"``).
        display_name: Human-readable name shown in the UI.
        description: Simplified, layman-friendly explanation shown by default in the UI.
        technical_description: Concise technical description for readers familiar with
            image-quality algorithms (e.g. cites the paper, algorithm, or metric formula).
            Shown when the user toggles to "Technical" mode on the Scoring page.
        version: Implementation version string (e.g. ``"1"``).  Increment this
            whenever the scoring algorithm changes in a way that would produce
            different scores for the same image, so that previously scored
            images can be identified and re-scored.
        variants: Available model/algorithm variants. Metrics are defined on
            variants, so scorers should declare at least one variant.
        default_variant_id: The variant used when none is specified; should
            match one of the declared variants.
        requires_extras: Optional-dependency extras needed (e.g. ``["aesthetic"]``).
    """

    scorer_id: str
    display_name: str
    description: str = ""
    technical_description: str = ""
    version: str = "1"
    variants: tuple[VariantSpec, ...] = field(default_factory=tuple)
    default_variant_id: str = "default"
    requires_extras: tuple[str, ...] = field(default_factory=tuple)

    def metrics_for_variant(self, variant_id: str | None = None) -> tuple[MetricSpec, ...]:
        """Return the metrics produced by *variant_id*."""
        vid = variant_id or self.default_variant_id
        variant = next((v for v in self.variants if v.variant_id == vid), None)
        if variant is None:
            return ()
        return variant.metrics

    def all_metrics(self) -> tuple[MetricSpec, ...]:
        """Return all unique metrics across variants, preserving first-seen order."""
        seen: set[str] = set()
        metrics: list[MetricSpec] = []
        for metric in [m for v in self.variants for m in v.metrics]:
            if metric.key in seen:
                continue
            seen.add(metric.key)
            metrics.append(metric)
        return tuple(metrics)


def modules_available(*module_names: str) -> bool:
    """Return ``True`` when every top-level module in *module_names* is installed.

    Uses :func:`importlib.util.find_spec` so availability checks complete in
    <1 ms without importing heavy ML frameworks (``torch``, ``transformers``,
    ``open_clip``, ``pyiqa``) when listing scorers on ``/scoring``.
    """
    try:
        return all(importlib.util.find_spec(name) is not None for name in module_names)
    except (ImportError, ValueError):
        return False


def is_cuda_oom(exc: BaseException) -> bool:
    """Return ``True`` when *exc* represents a CUDA out-of-memory error."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    return "out of memory" in str(exc).lower()


def release_cuda_cache() -> None:
    """Clear PyTorch's CUDA caching allocator if ``torch`` is loaded and CUDA is active."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()


def group_indices_by_shape(tensors: list[Any]) -> list[list[int]]:
    """Group positions of non-``None`` tensors that share the same ``shape``.

    Thumbnails keep their aspect ratio, so a chunk typically mixes e.g.
    512x384 and 384x512 images.  ``torch.stack`` cannot batch those together;
    scorers that feed native-size images to a model batch each shape group
    separately instead of falling back to one image at a time.  Groups are
    returned in order of first appearance; positions keep their input order.
    """
    groups: dict[tuple[int, ...], list[int]] = {}
    for i, t in enumerate(tensors):
        if t is None:
            continue
        groups.setdefault(tuple(t.shape), []).append(i)
    return list(groups.values())


def _run_pipelined_batches(
    chunks: list[list[Path]],
    preprocess_fn: Callable[[list[Path]], tuple[Any, set[int]]],
    infer_fn: Callable[[Any, set[int], list[Path]], list[dict[str, float]]],
    prefetch: int = 2,
) -> list[dict[str, float]]:
    """Run batched scoring with CPU preprocessing and GPU inference pipelined.

    A background thread runs *preprocess_fn* on each chunk concurrently with
    the main thread running *infer_fn* on the previously preprocessed chunk,
    so that CPU image loading and transformation overlap with GPU model inference.

    Args:
        chunks: Non-overlapping sub-lists of image paths to process in order.
        preprocess_fn: CPU-side function.  Receives a list of paths and returns
            ``(preprocessed, failed)`` where ``failed`` is a ``set[int]`` of
            chunk-positions that could not be loaded.  Must not raise; handle
            errors internally and record them in *failed*.
        infer_fn: GPU-side function.  Receives ``(preprocessed, failed, chunk)``
            and returns a list of score dicts — one per path in ``chunk``.
        prefetch: Maximum number of pre-processed chunks to buffer in the queue
            before the producer blocks.  Higher values use more CPU memory but
            keep the GPU better fed.

    Returns:
        Concatenated list of score dicts for all chunks, in input order.
    """
    cancel = threading.Event()
    outer_cancel_check = _current_cancel_check()

    def _is_cancelled() -> bool:
        return cancel.is_set() or (outer_cancel_check is not None and outer_cancel_check())

    q: queue.Queue[tuple[Any, set[int], list[Path]] | None] = queue.Queue(maxsize=prefetch)

    def _producer() -> None:
        try:
            with scoring_cancel_scope(_is_cancelled):
                for chunk in chunks:
                    if _is_cancelled():
                        return
                    try:
                        preprocessed, failed = preprocess_fn(chunk)
                    except ScoringCancelled:
                        return
                    while True:
                        if _is_cancelled():
                            return
                        try:
                            q.put((preprocessed, failed, chunk), timeout=0.1)
                            break
                        except queue.Full:
                            if _is_cancelled():
                                return
        finally:
            while True:
                try:
                    q.put(None, timeout=0.1)  # sentinel — always placed so consumer unblocks
                    break
                except queue.Full:
                    if cancel.is_set():
                        break

    producer = threading.Thread(target=_producer, daemon=True)
    producer.start()

    results: list[dict[str, float]] = []
    try:
        while True:
            if _is_cancelled():
                raise ScoringCancelled
            try:
                item = q.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            if _is_cancelled():
                raise ScoringCancelled
            preprocessed, failed, chunk = item
            results.extend(infer_fn(preprocessed, failed, chunk))
        if _is_cancelled():
            raise ScoringCancelled
    except BaseException:
        cancel.set()
        # Drain the queue so the producer is not blocked on a full put() and
        # can observe the cancel event and exit promptly.
        try:
            while True:
                q.get_nowait()
        except queue.Empty:
            pass
        raise
    finally:
        producer.join()

    return results


class BaseScorer(ABC):
    """Abstract base class for all scorers.

    Subclasses must implement :meth:`spec`, :meth:`is_available`, and
    :meth:`score_batch`.  The class method :meth:`create` is provided as a
    convenience factory; override it if the scorer needs non-trivial
    initialisation (e.g. loading a model).

    Scorer instances are *stateful* (they may hold a loaded model), but they
    must be safe to use from a single thread at a time.

    Attributes:
        variant_id: The active variant for this instance.  Defaults to the
            spec's ``default_variant_id`` when ``None`` is passed.
    """

    #: ``True`` for scorers that only need the stored CLIP ViT-L/14 image
    #: embedding (``clip_embeddings``).  The pipeline then calls
    #: :meth:`score_clip_embeddings` for assets that have one and falls back
    #: to :meth:`score_batch` on the thumbnail for the rest.
    consumes_clip_embeddings: bool = False

    #: ``True`` for prompt-conditioned AI quality scorers (e.g. PickScore,
    #: HPS v2.1, ImageReward).  The pipeline resolves each asset's prompt from
    #: embedded PNGInfo/EXIF metadata or Florence-2 captions and calls
    #: :meth:`score_batch_with_prompts`, skipping assets that have neither.
    requires_prompt: bool = False

    #: ``False`` for scorers that decode images with something other than
    #: :func:`takeout_rater.scoring.shared_decode.open_rgb` (e.g. OpenCV), so
    #: a shared pass does not decode thumbnails on their behalf.
    uses_shared_decode: bool = True

    def __init__(self, variant_id: str | None = None, **kwargs: Any) -> None:
        self.variant_id = variant_id or self.spec().default_variant_id
        super().__init__(**kwargs)

    # ------------------------------------------------------------------
    # Class-level API (introspection without instantiation)
    # ------------------------------------------------------------------

    @classmethod
    @abstractmethod
    def spec(cls) -> ScorerSpec:
        """Return the static description of this scorer."""

    @classmethod
    @abstractmethod
    def is_available(cls) -> bool:
        """Return ``True`` if all required dependencies are installed.

        This check must be *fast* (no model loading).  It is used at startup
        to determine which scorers can be offered to the user.
        """

    @classmethod
    def create(cls, variant_id: str | None = None, **kwargs: Any) -> BaseScorer:
        """Instantiate the scorer, optionally selecting a variant.

        The default implementation calls ``cls(variant_id=variant_id, **kwargs)``.
        Override when construction is more involved.
        """
        return cls(variant_id=variant_id, **kwargs)  # type: ignore[call-arg]

    @classmethod
    def gpu_memory_estimate_mb(cls, variant_id: str | None = None) -> int:
        """Rough peak GPU memory held by this variant during inference, in MiB.

        Used to decide which scorer variants can stay loaded together in one
        shared-decode pass (see
        :func:`takeout_rater.scoring.pipeline.plan_scorer_groups`).  It should
        cover both loaded weights and peak batch workspace/activations (or
        reserved ONNX Runtime CUDA arena).  CPU-only scorers return ``0``.
        The default is deliberately conservative.
        """
        return 1024

    @classmethod
    def gpu_memory_share_key(cls, variant_id: str | None = None) -> str | None:
        """Key of a model shared with other scorers, counted once per group.

        LAION and CLIP-IQA both use the CLIP ViT-L/14 singleton, so loading
        both costs the backbone only once.
        """
        return None

    # ------------------------------------------------------------------
    # Instance API
    # ------------------------------------------------------------------

    @abstractmethod
    def score_batch(
        self,
        image_paths: list[Path],
        *,
        variant_id: str | None = None,
    ) -> list[dict[str, float]]:
        """Score a batch of images.

        Args:
            image_paths: Absolute paths to image files.
            variant_id: Which variant to use; falls back to the spec default.

        Returns:
            A list (same length as ``image_paths``) of dicts mapping
            ``metric_key`` → ``float`` value.  Keys must be a subset of
            those declared by the active :class:`VariantSpec`.
        """

    def embedding_model_key(self) -> str | None:
        """Storage key of the stored image embeddings consumed by this scorer.

        Returns ``None`` when the scorer always reads thumbnails.  Defaults to
        ``"clip-vit-l-14"`` when :attr:`consumes_clip_embeddings` is ``True``.
        Subclasses that consume another backbone's stored embeddings (e.g.
        SigLIP 2) override this method and :meth:`embedding_dim`.
        """
        if not self.consumes_clip_embeddings:
            return None
        from takeout_rater.db.queries import CLIP_L14_MODEL_KEY

        return CLIP_L14_MODEL_KEY

    def embedding_dim(self) -> int:
        """Expected float32 dimension of embeddings returned for :meth:`embedding_model_key`."""
        return 768

    def score_clip_embeddings(self, embeddings: Any) -> list[dict[str, float]]:
        """Score assets from their stored, L2-normalised image embeddings.

        Only called when :meth:`embedding_model_key` returns a non-``None`` key.

        Args:
            embeddings: ``numpy`` float32 array of shape ``(N, D)`` where
                ``D == self.embedding_dim()``.

        Returns:
            One metric dict per row, like :meth:`score_batch`.
        """
        raise NotImplementedError

    def score_batch_with_prompts(
        self,
        image_paths: list[Path],
        prompts: list[str],
        *,
        variant_id: str | None = None,
    ) -> list[dict[str, float]]:
        """Score a batch of ``(image_path, prompt)`` pairs.

        Only called when :attr:`requires_prompt` is ``True``.
        """
        raise NotImplementedError

    def score_one(
        self,
        image_path: Path,
        *,
        variant_id: str | None = None,
    ) -> dict[str, float]:
        """Convenience wrapper: score a single image."""
        results = self.score_batch([image_path], variant_id=variant_id)
        return results[0]


class ScorerNotApplicableError(ValueError):
    """Raised when a scorer cannot run on this library (e.g. missing user data).

    "Score all" skips the scorer and carries on with the others; an explicit
    run of that scorer reports the message as the job error.
    """


class LibraryScorer(BaseScorer):
    """A scorer whose values depend on the whole library, not one image.

    Example: semantic outlier detection, where a photo's score depends on how
    close its nearest neighbours are.  Such scores cannot be computed one batch
    at a time, so :func:`~takeout_rater.scoring.pipeline.run_scorer` calls
    :meth:`score_library` once instead of :meth:`score_batch`, and stores the
    returned rows like any other score (so they sort and filter the same way).
    """

    def score_batch(
        self,
        image_paths: list[Path],
        *,
        variant_id: str | None = None,
    ) -> list[dict[str, float]]:
        raise NotImplementedError(
            f"{type(self).__name__} scores the whole library; use score_library()"
        )

    def check_applicable(self, conn: Any) -> str | None:
        """Return a human-readable skip reason if this scorer cannot run, else ``None``."""
        return None

    @abstractmethod
    def pending_count(self, conn: Any, *, scorer_version: str) -> int:
        """Return how many scoreable assets lack a current-version score.

        ``run_scorer`` skips the run when this is 0 and ``skip_existing`` is set;
        otherwise the whole library is rescored, since adding photos changes
        everyone's neighbours.
        """

    @abstractmethod
    def score_library(
        self,
        conn: Any,
        *,
        on_progress: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> list[tuple[int, dict[str, float]]] | None:
        """Score every scoreable asset; return ``(asset_id, metrics)`` pairs.

        Returns ``None`` when cancelled (nothing is written).
        """

"""Face quality scorer: eyes open, smile, facing the camera, sharpness, cut-off.

Rates the *people* in a photo rather than the photo as a whole, for picking the
best frame of a burst and for filtering and sorting portraits and group shots.

Per face it runs, on the thumbnail:

- InsightFace ``buffalo_l`` SCRFD detection (bounding box, 5 keypoints),
- the 106-point 2D landmark model (eye opening, in-frame check),
- the 68-point 3D landmark model (head pose: yaw / pitch),
- the FER+ expression model (smile = "happiness" probability),

and derives 0–1 dimensions with :mod:`takeout_rater.faces.quality`.  Faces
far smaller than the largest face are treated as background and ignored.

Per-photo metrics (all 0–1 except ``face_count``):

- ``face_quality`` — mean and worst face quality averaged.
- ``face_quality_worst`` — the worst face; one blink sinks a group shot.
- ``eyes_open`` — worst face.
- ``smile`` / ``facing_camera`` / ``face_sharpness`` — mean over faces.
- ``face_visible`` — worst face; low when a face is cut off by the frame edge
  or partly hidden.
- ``face_count`` — number of faces rated.  Photos without faces store only
  ``face_count = 0``, so they are not re-analysed and drop out of
  face-metric filters.

Models: InsightFace ``buffalo_l`` (already used by face detection, cached in
``~/.insightface``) and FER+ ``emotion-ferplus-8.onnx`` (35 MB, MIT, from the
ONNX model zoo; downloaded on first use via the HuggingFace Hub cache).  All
inference runs through ONNX Runtime on CUDA when available, else CPU.
"""

from __future__ import annotations

import importlib.util
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from takeout_rater.faces.quality import (
    PHOTO_METRIC_KEYS,
    FaceQuality,
    aggregate_faces,
    build_face_quality,
    sharpness_raw,
)
from takeout_rater.scoring.scorers.base import (
    BaseScorer,
    MetricSpec,
    ScorerSpec,
    ScoringCancelled,
    VariantSpec,
    check_scoring_cancelled,
)

logger = logging.getLogger(__name__)

#: InsightFace model pack (detection + landmarks + gender/age).
_MODEL_PACK = "buffalo_l"
#: InsightFace modules needed; recognition is handled by FaceDetector.
_ALLOWED_MODULES = ["detection", "landmark_2d_106", "landmark_3d_68", "genderage"]
#: Detector input size; thumbnails are at most 512 px so 640 covers them.
_DET_SIZE = (640, 640)
_DET_THRESH = 0.5

#: FER+ expression model (ONNX model zoo, MIT licence).
_FER_HF_REPO = "onnxmodelzoo/emotion-ferplus-8"
_FER_FILENAME = "emotion-ferplus-8.onnx"
_FER_FALLBACK_URL = (
    "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/"
    "body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"
)
_FER_SHA256 = "a2a2ba6a335a3b29c21acb6272f962bd3d47f84952aaffa03b60986e04efa61c"
#: FER+ input side (grayscale).
_FER_INPUT_PX = 64

#: Thumbnail decode threads.
_DECODE_WORKERS = 4


_METRICS: tuple[MetricSpec, ...] = (
    MetricSpec(
        key="face_quality",
        display_name="Face quality",
        description=(
            "Overall rating of the people in the photo (0–1): eyes open, facing the "
            "camera, sharp, fully in frame, smiling. Average of the mean face and the "
            "worst face, so one bad face pulls a group shot down."
        ),
    ),
    MetricSpec(
        key="face_quality_worst",
        display_name="Worst face",
        description="Quality of the worst-rated face in the photo (0–1).",
    ),
    MetricSpec(
        key="eyes_open",
        display_name="Eyes open",
        description=(
            "How open the eyes are, for the face with the most closed eyes (0 = a blink, "
            "1 = everyone's eyes open)."
        ),
    ),
    MetricSpec(
        key="smile",
        display_name="Smile",
        description="Average smile probability across faces (0–1).",
    ),
    MetricSpec(
        key="facing_camera",
        display_name="Facing camera",
        description=(
            "How directly the faces point at the camera, from head pose (1 = straight "
            "on, ~0.5 at a 40° head turn)."
        ),
    ),
    MetricSpec(
        key="face_sharpness",
        display_name="Face sharpness",
        description="Average focus / motion-blur sharpness of the faces (0–1).",
    ),
    MetricSpec(
        key="face_visible",
        display_name="Face fully visible",
        description=(
            "Lowest across faces: 1 when the face is fully inside the frame and "
            "unobstructed, lower when cut off at the edge or partly hidden."
        ),
    ),
    MetricSpec(
        key="face_count",
        display_name="Faces rated",
        description=(
            "Number of faces rated (tiny background faces are ignored). 0 for photos without faces."
        ),
        min_value=0.0,
        max_value=20.0,
    ),
)

assert tuple(m.key for m in _METRICS) == PHOTO_METRIC_KEYS


def _onnx_providers(*, use_tensorrt: bool = True) -> list[Any]:
    from takeout_rater.config import get_model_cache_dir
    from takeout_rater.scoring.scorers.trt_utils import (
        build_trt_provider_entry,
        preload_ort_dlls,
        scorer_accelerator,
        use_fp16,
    )

    preload_ort_dlls()
    try:
        import onnxruntime as ort

        available = set(ort.get_available_providers())
    except Exception:  # noqa: BLE001
        return ["CPUExecutionProvider"]

    providers: list[Any] = []
    if (
        use_tensorrt
        and scorer_accelerator() == "tensorrt"
        and "TensorrtExecutionProvider" in available
    ):
        providers.append(
            build_trt_provider_entry(get_model_cache_dir("onnxruntime-trt"), fp16=use_fp16())
        )
    if "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


def _has_gpu_provider(providers: list[Any]) -> bool:
    for entry in providers:
        name = entry[0] if isinstance(entry, tuple) else entry
        if name in {"TensorrtExecutionProvider", "CUDAExecutionProvider"}:
            return True
    return False


def _decode(path: Path) -> Any:
    """Decode an image as a BGR array (Unicode-path safe), or ``None``."""
    import cv2
    import numpy as np

    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


class FaceQualityScorer(BaseScorer):
    """Per-face eyes / smile / pose / sharpness / visibility, aggregated per photo."""

    #: Decodes with OpenCV (calibrated on cv2 pixels), not the shared Pillow decode.
    uses_shared_decode = False

    def __init__(self, variant_id: str | None = None, **kwargs: Any) -> None:
        super().__init__(variant_id=variant_id, **kwargs)
        self._app: Any = None
        self._fer: Any = None
        self._fer_input: str = ""
        self._last_batch_faces: list[list[FaceQuality] | None] = []

    @classmethod
    def spec(cls) -> ScorerSpec:
        return ScorerSpec(
            scorer_id="face_quality",
            display_name="Face Quality",
            description=(
                "Rates each person in a photo (eyes open, smiling, facing the camera, "
                "sharpness, fully in frame) and estimates per-face age and gender for "
                "the photo's Faces tab. Group shots are also judged by their worst face "
                "so one blink sinks the frame — handy for picking the best shot of a burst."
            ),
            technical_description=(
                "InsightFace buffalo_l SCRFD detection + 2d106det landmarks (eye aspect "
                "ratio) + 1k3d68 (head yaw/pitch) + genderage (age/gender estimates); "
                "FER+ (emotion-ferplus-8) happiness probability for smiles; "
                "contrast-normalised Laplacian variance on a ≤48 px aligned face crop "
                "for sharpness; in-frame landmark fraction and detection score for "
                "cut-off/occlusion. Per-face attributes are stored in face_attributes; "
                "photo-level metrics ignore faces < 35 % of the largest face's height "
                "or with detection score < 0.6."
            ),
            version="2",
            variants=(
                VariantSpec(
                    variant_id="buffalo_l",
                    display_name="InsightFace buffalo_l + FER+",
                    description=(
                        "InsightFace detection, landmarks, and gender/age estimation with "
                        "the FER+ expression model."
                    ),
                    primary_metric_key="face_count",
                    metrics=_METRICS,
                ),
            ),
            default_variant_id="buffalo_l",
            requires_extras=(),
        )

    @classmethod
    def gpu_memory_estimate_mb(cls, variant_id: str | None = None) -> int:
        return 700  # InsightFace buffalo_l + FER+ on ONNX Runtime

    @classmethod
    def is_available(cls) -> bool:
        return all(
            importlib.util.find_spec(mod) is not None
            for mod in ("insightface", "cv2", "onnxruntime", "numpy")
        )

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    @staticmethod
    def _download_fer_model() -> Path:
        """Return the local path of the FER+ ONNX model, downloading it once."""
        import hashlib

        try:
            from huggingface_hub import hf_hub_download

            return Path(hf_hub_download(repo_id=_FER_HF_REPO, filename=_FER_FILENAME))
        except Exception as exc:  # noqa: BLE001
            logger.warning("FER+ download from HuggingFace failed (%s); trying GitHub", exc)

        import urllib.request

        cache_dir = Path.home() / ".cache" / "takeout-rater" / "models"
        target = cache_dir / _FER_FILENAME
        if not target.exists():
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".part")
            urllib.request.urlretrieve(_FER_FALLBACK_URL, tmp)  # noqa: S310
            digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
            if digest != _FER_SHA256:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"FER+ model checksum mismatch ({digest})")
            tmp.replace(target)
        return target

    def _ensure_loaded(self) -> None:
        if self._app is not None:
            return
        from takeout_rater.faces.detector import FaceDetector

        FaceDetector._preload_onnxruntime_cuda_dlls()  # noqa: SLF001
        from takeout_rater.faces.align import patch_insightface_face_align

        patch_insightface_face_align()
        import onnxruntime as ort
        from insightface.app import FaceAnalysis

        providers = _onnx_providers(use_tensorrt=True)
        try:
            app = FaceAnalysis(
                name=_MODEL_PACK, allowed_modules=_ALLOWED_MODULES, providers=providers
            )
            app.prepare(
                ctx_id=0 if _has_gpu_provider(providers) else -1,
                det_thresh=_DET_THRESH,
                det_size=_DET_SIZE,
            )
            fer = ort.InferenceSession(str(self._download_fer_model()), providers=providers)
        except Exception:  # noqa: BLE001
            if not any(
                (p[0] if isinstance(p, tuple) else p) == "TensorrtExecutionProvider"
                for p in providers
            ):
                raise
            logger.warning(
                "Face quality TensorRT initialisation failed; falling back to CUDA/CPU",
                exc_info=True,
            )
            providers = _onnx_providers(use_tensorrt=False)
            app = FaceAnalysis(
                name=_MODEL_PACK, allowed_modules=_ALLOWED_MODULES, providers=providers
            )
            app.prepare(
                ctx_id=0 if _has_gpu_provider(providers) else -1,
                det_thresh=_DET_THRESH,
                det_size=_DET_SIZE,
            )
            fer = ort.InferenceSession(str(self._download_fer_model()), providers=providers)
        self._fer_input = fer.get_inputs()[0].name
        self._fer = fer
        self._app = app
        logger.info("Face quality scorer loaded (providers=%s)", providers)

    def close(self) -> None:
        """Release the ONNX sessions."""
        self._app = None
        self._fer = None

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _expression_probs(self, image_bgr: Any, kps: Any) -> list[float] | None:
        import cv2
        import numpy as np
        from insightface.utils import face_align

        try:
            matrix = face_align.estimate_norm(np.asarray(kps, dtype=np.float32), image_size=112)
            matrix = matrix * (_FER_INPUT_PX / 112.0)
            crop = cv2.warpAffine(
                image_bgr,
                matrix,
                (_FER_INPUT_PX, _FER_INPUT_PX),
                flags=cv2.INTER_AREA,
                borderMode=cv2.BORDER_REPLICATE,
            )
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)[None, None]
            logits = self._fer.run(None, {self._fer_input: gray})[0][0]
        except Exception:  # noqa: BLE001
            logger.debug("FER+ inference failed", exc_info=True)
            return None
        exp = np.exp(logits - logits.max())
        return (exp / exp.sum()).tolist()

    def analyze_image(self, image_bgr: Any) -> list[FaceQuality]:
        """Detect and rate every face in a BGR image."""
        self._ensure_loaded()
        height, width = image_bgr.shape[:2]
        results: list[FaceQuality] = []
        for face in self._app.get(image_bgr):
            check_scoring_cancelled()
            landmarks = getattr(face, "landmark_2d_106", None)
            kps = getattr(face, "kps", None)
            if landmarks is None or kps is None:
                continue
            try:
                sharp = sharpness_raw(image_bgr, kps)
            except Exception:  # noqa: BLE001
                logger.debug("Sharpness measurement failed", exc_info=True)
                sharp = 0.0
            raw_age = getattr(face, "age", None)
            raw_gender = getattr(face, "gender", None)
            results.append(
                build_face_quality(
                    bbox=face.bbox.tolist(),
                    det_score=float(face.det_score),
                    landmarks_106=landmarks,
                    pose=getattr(face, "pose", None),
                    expression_probs=self._expression_probs(image_bgr, kps),
                    sharpness_raw_value=sharp,
                    width=width,
                    height=height,
                    age=float(raw_age) if raw_age is not None else None,
                    gender=int(raw_gender) if raw_gender is not None else None,
                )
            )
        return results

    def score_batch(
        self,
        image_paths: list[Path],
        *,
        variant_id: str | None = None,
    ) -> list[dict[str, float]]:
        """Score each image; undecodable images return ``{}`` and are retried later."""
        self._last_batch_faces = []
        if not image_paths:
            return []
        check_scoring_cancelled()
        self._ensure_loaded()
        check_scoring_cancelled()

        results: list[dict[str, float]] = []
        batch_faces: list[list[FaceQuality] | None] = []
        pool = ThreadPoolExecutor(max_workers=_DECODE_WORKERS)
        cancelled = False
        futures = [pool.submit(_decode, path) for path in image_paths]
        try:
            for path, fut in zip(image_paths, futures, strict=True):
                check_scoring_cancelled()
                image = fut.result()
                check_scoring_cancelled()
                if image is None:
                    logger.debug("Could not decode %s", path)
                    results.append({})
                    batch_faces.append(None)
                    continue
                try:
                    faces = self.analyze_image(image)
                except ScoringCancelled:
                    raise
                except Exception:  # noqa: BLE001
                    logger.warning("Face quality analysis failed for %s", path, exc_info=True)
                    results.append({})
                    batch_faces.append(None)
                    continue
                batch_faces.append(faces)
                results.append(aggregate_faces(faces))
        except ScoringCancelled:
            cancelled = True
            for fut in futures:
                fut.cancel()
            raise
        finally:
            pool.shutdown(wait=not cancelled, cancel_futures=cancelled)
        self._last_batch_faces = batch_faces
        return results

    def persist_last_batch(self, conn: Any, asset_ids: list[int]) -> int:
        """Persist per-face attributes from the most recent ``score_batch()`` call."""
        from takeout_rater.db.queries import replace_assets_face_attributes

        if not self._last_batch_faces or len(self._last_batch_faces) != len(asset_ids):
            return 0

        asset_faces: dict[int, list[dict[str, Any]]] = {}
        for aid, faces in zip(asset_ids, self._last_batch_faces, strict=True):
            if faces is None:
                continue
            asset_faces[aid] = [
                {
                    "face_index": idx,
                    "bbox_x1": f.bbox[0],
                    "bbox_y1": f.bbox[1],
                    "bbox_x2": f.bbox[2],
                    "bbox_y2": f.bbox[3],
                    "det_score": f.det_score,
                    "age": f.age,
                    "gender": f.gender,
                    "eyes_open": f.eyes_open,
                    "smile": f.smile,
                    "facing_camera": f.facing_camera,
                    "sharpness": f.sharpness,
                    "visible": f.visible,
                    "quality": f.quality,
                }
                for idx, f in enumerate(faces)
            ]
        self._last_batch_faces = []
        return replace_assets_face_attributes(conn, asset_faces)

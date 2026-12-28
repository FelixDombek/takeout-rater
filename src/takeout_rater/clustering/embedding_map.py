"""3-D embedding map builder for CLIP image embeddings.

Pipeline
--------
1. **StandardScaler** – normalise each of the 768 dimensions to zero mean and
   unit variance so that no single feature dominates the reduction.
2. **PCA** – reduce to 50 components (or fewer when the dataset is small) to
   remove noise before the expensive UMAP step.
3. **UMAP** – project the 50-D output to 3 dimensions using cosine metric for
   the nearest-neighbour graph (CLIP embeddings are already unit-normalised).
4. **Clustering** – cluster the 3-D coordinates with K-Means or HDBSCAN so
   each point can be coloured by group in the frontend.
5. **Representative selection** – for each cluster the asset whose 3-D
   coordinate is closest to the cluster centroid is chosen as the
   representative thumbnail.

The result is returned as a plain ``dict`` that can be serialised directly to
JSON:

.. code-block:: json

    {
        "points": [
            {"asset_id": 123, "x": 1.23, "y": -0.45, "z": 0.67,
             "cluster_id": 2, "relpath": "Photos/img.jpg"}
        ],
        "clusters": [
            {"cluster_id": 0, "representative_asset_id": 456, "size": 10}
        ],
        "total": 500
    }
"""

from __future__ import annotations

import contextlib
import logging
import math
import threading
from collections.abc import Callable, Iterator
from typing import Any

from takeout_rater.clustering.embedding_map_progress import (
    CLUSTER_ONLY,
    STAGE_CLUSTER,
    STAGE_FINALIZE,
    STAGE_LAYOUT,
    STAGE_NEIGHBORS,
    STAGE_REDUCE,
    BuildProgress,
)

_log = logging.getLogger(__name__)

_DIM = 768  # ViT-L/14 embedding dimension
_PCA_COMPONENTS = 50
_UMAP_COMPONENTS = 3
_UMAP_METRIC = "cosine"
_COORD_DECIMALS = 4
_MIN_UMAP_N = 15  # UMAP needs at least this many samples to be meaningful
_MIN_CLUSTERS = 2  # always create at least 2 clusters when n ≥ 2
_DEFAULT_MAX_CLUSTERS = 24  # cap to keep the legend readable
_HDBSCAN_MIN_SAMPLES = 15  # neighbours that define local density, as in the UMAP step
_CLUSTERING_METHODS = {"kmeans", "hdbscan"}


def _n_clusters(n: int, max_clusters: int = _DEFAULT_MAX_CLUSTERS) -> int:
    """Return a sensible number of KMeans clusters for *n* points.

    Uses the common heuristic ``k ≈ √n``, capped at ``max_clusters`` to
    keep the legend readable and at ``n`` so KMeans never asks for more
    clusters than there are data points.
    """
    if max_clusters < 1:
        raise ValueError("max_clusters must be at least 1")
    if n < 2:
        return 1
    return min(max_clusters, max(_MIN_CLUSTERS, int(math.sqrt(n))), n)


def _normalise_cluster_labels(labels: Any) -> Any:
    """Renumber non-noise cluster labels to stable ``0..N`` ids.

    HDBSCAN uses ``-1`` for noise; that label is preserved so the frontend can
    display noise separately.
    """
    import numpy as np

    normalised = np.full(labels.shape, -1, dtype=int)
    cluster_ids = sorted(int(label) for label in np.unique(labels) if int(label) >= 0)
    for new_id, old_id in enumerate(cluster_ids):
        normalised[labels == old_id] = new_id
    return normalised


def _cap_hdbscan_clusters(coords: Any, labels: Any, max_clusters: int) -> Any:
    """Merge excess HDBSCAN clusters into the nearest retained cluster.

    HDBSCAN does not expose a hard maximum-cluster parameter.  We keep the
    largest clusters up to ``max_clusters`` and reassign points from smaller
    clusters to the nearest retained centroid.  Noise (``-1``) remains noise.
    """
    import numpy as np

    cluster_ids = [int(label) for label in np.unique(labels) if int(label) >= 0]
    if len(cluster_ids) <= max_clusters:
        return labels

    sizes = {cid: int((labels == cid).sum()) for cid in cluster_ids}
    retained = sorted(cluster_ids, key=lambda cid: (-sizes[cid], cid))[:max_clusters]
    retained_array = np.asarray(retained, dtype=labels.dtype)
    retained_centroids = np.stack(
        [coords[labels == cid].mean(axis=0) for cid in retained],
        axis=0,
    )

    capped = labels.copy()
    retained_set = set(retained)
    for cid in cluster_ids:
        if cid in retained_set:
            continue
        indices = np.where(labels == cid)[0]
        if indices.size == 0:
            continue
        cluster_points = coords[indices]
        distances = np.linalg.norm(
            cluster_points[:, np.newaxis, :] - retained_centroids[np.newaxis, :, :],
            axis=2,
        )
        nearest = np.argmin(distances, axis=1)
        capped[indices] = retained_array[nearest]
    return capped


def _cluster_coords(
    coords: Any,
    method: str,
    max_clusters: int,
) -> tuple[Any, dict[int, Any]]:
    """Cluster 3-D coordinates and return labels plus representative centroids."""
    import numpy as np

    n = coords.shape[0]
    if max_clusters < 1:
        raise ValueError("max_clusters must be at least 1")
    if method not in _CLUSTERING_METHODS:
        raise ValueError(f"Unsupported clustering method: {method}")
    if n == 0:
        return np.array([], dtype=int), {}
    if n == 1:
        return np.zeros(1, dtype=int), {0: coords[0]}

    if method == "kmeans":
        from sklearn.cluster import KMeans

        k = _n_clusters(n, max_clusters=max_clusters)
        km = KMeans(n_clusters=k, random_state=42, n_init="auto")
        labels = km.fit_predict(coords)
        centroids = {cid: km.cluster_centers_[cid] for cid in range(k)}
        return labels, centroids

    from sklearn.cluster import HDBSCAN

    min_cluster_size = max(2, math.ceil(n / max_clusters))
    # min_samples defaults to min_cluster_size, and HDBSCAN keeps that many
    # neighbours of every point in memory: over 10 GB for 120,000 photos.
    min_samples = min(_HDBSCAN_MIN_SAMPLES, min_cluster_size)
    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        copy=True,  # type: ignore[arg-type]
    )
    labels = clusterer.fit_predict(coords)
    labels = _cap_hdbscan_clusters(coords, labels, max_clusters=max_clusters)
    labels = _normalise_cluster_labels(labels)

    centroids: dict[int, Any] = {}
    for cid in sorted(int(label) for label in np.unique(labels)):
        centroids[cid] = coords[labels == cid].mean(axis=0)
    return labels, centroids


#: ``on_epoch`` callback of the build running in the current thread, if any.
_epoch_listener = threading.local()
_install_lock = threading.Lock()


def _install_epoch_dispatcher() -> None:
    """Make UMAP's epoch loops report to the calling thread's listener.

    UMAP has no progress callback.  Its epoch loops iterate over
    ``tqdm(range(n_epochs))``, so that name is wrapped, once and for good, in
    the module holding the loops (``umap.layouts``).  Threads without a
    listener get the original ``tqdm``.  Restoring it after each build would
    break other builds: one for a library that was just switched away from can
    still be winding down while the next one runs.
    """
    import umap.layouts as layouts

    with _install_lock:
        original = getattr(layouts, "tqdm", None)
        if original is None:
            _log.warning("umap.layouts no longer uses tqdm; epoch progress is unavailable")
            return
        if getattr(original, "reports_epochs", False):
            return

        def _dispatching_tqdm(iterable: Any = None, *args: Any, **kwargs: Any) -> Any:
            on_epoch = getattr(_epoch_listener, "callback", None)
            if iterable is None or on_epoch is None:
                return original(iterable, *args, **kwargs)

            def _epochs() -> Iterator[Any]:
                total = len(iterable)
                for done, item in enumerate(iterable, start=1):
                    yield item
                    on_epoch(done, total)

            return _epochs()

        _dispatching_tqdm.reports_epochs = True  # type: ignore[attr-defined]
        layouts.tqdm = _dispatching_tqdm  # pyright: ignore[reportPrivateImportUsage]


@contextlib.contextmanager
def _track_umap_epochs(on_epoch: Callable[[int, int], None]) -> Iterator[None]:
    """Call *on_epoch* with ``(done, total)`` after every UMAP layout epoch.

    Applies to layouts run by the calling thread.  An exception raised by
    *on_epoch* aborts the layout, which is how a build is cancelled.  If a
    future UMAP release drops ``tqdm`` the build still works, just without
    per-epoch progress.
    """
    _install_epoch_dispatcher()
    _epoch_listener.callback = on_epoch
    try:
        yield
    finally:
        _epoch_listener.callback = None


def _empty_map(params: dict[str, Any]) -> dict[str, Any]:
    return {"points": [], "clusters": [], "total": 0, "params": params}


def _check_params(clustering_method: str, max_clusters: int) -> dict[str, Any]:
    if clustering_method not in _CLUSTERING_METHODS:
        raise ValueError(f"Unsupported clustering method: {clustering_method}")
    if max_clusters < 1:
        raise ValueError("max_clusters must be at least 1")
    return {"clustering_method": clustering_method, "max_clusters": max_clusters}


def _project(mat: Any, progress: BuildProgress) -> Any:
    """Project the ``(N, 768)`` embedding matrix to ``(N, 3)`` coordinates."""
    import numpy as np
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    n = mat.shape[0]
    progress.begin(STAGE_REDUCE)
    mat_scaled = StandardScaler().fit_transform(mat)
    pca_components = min(_PCA_COMPONENTS, n - 1, mat_scaled.shape[1])
    if pca_components < 1:
        mat_pca = np.zeros((n, 1), dtype=float)
    else:
        mat_pca = PCA(n_components=pca_components, random_state=42).fit_transform(mat_scaled)

    progress.begin(STAGE_NEIGHBORS)
    if n >= _MIN_UMAP_N:
        import umap

        reducer = umap.UMAP(  # pyright: ignore[reportPrivateImportUsage]
            n_components=_UMAP_COMPONENTS,
            metric=_UMAP_METRIC,
            n_neighbors=min(15, n - 1),
            min_dist=0.1,
            random_state=42,
        )

        def _on_epoch(done: int, total: int) -> None:
            if done == 1:
                progress.begin(STAGE_LAYOUT)
            progress.epoch(done, total)

        with _track_umap_epochs(_on_epoch):
            return np.asarray(reducer.fit_transform(mat_pca), dtype=float)

    # Too few samples for UMAP: use the leading PCA components, padded to 3.
    coords = np.zeros((n, _UMAP_COMPONENTS), dtype=float)
    used = min(_UMAP_COMPONENTS, mat_pca.shape[1])
    coords[:, :used] = mat_pca[:, :used]
    return coords


def _assemble(
    asset_ids: list[int],
    relpaths: list[str],
    coords: Any,
    params: dict[str, Any],
    progress: BuildProgress,
) -> dict[str, Any]:
    """Cluster *coords* and build the JSON-ready result."""
    import numpy as np

    progress.begin(STAGE_CLUSTER)
    cluster_labels, centroids = _cluster_coords(
        coords,
        method=params["clustering_method"],
        max_clusters=params["max_clusters"],
    )

    progress.begin(STAGE_FINALIZE)
    clusters = []
    for cid in sorted(int(cid) for cid in centroids):
        indices = np.where(cluster_labels == cid)[0]
        representative = None
        if indices.size:
            # The photo closest to the cluster's centroid represents it.
            dists = np.linalg.norm(coords[indices] - centroids[cid], axis=1)
            representative = int(asset_ids[int(indices[np.argmin(dists)])])
        clusters.append(
            {
                "cluster_id": cid,
                "representative_asset_id": representative,
                "size": int(indices.size),
            }
        )

    points = [
        {
            "asset_id": int(asset_id),
            "x": x,
            "y": y,
            "z": z,
            "cluster_id": label,
            "relpath": relpath,
        }
        for asset_id, relpath, (x, y, z), label in zip(
            asset_ids, relpaths, coords.tolist(), cluster_labels.tolist(), strict=True
        )
    ]
    return {"points": points, "clusters": clusters, "total": len(points), "params": params}


def _infer_embedding_dim(rows: list[tuple[int, bytes, str]]) -> int:
    """Infer float32 embedding dimensionality from the first non-empty blob."""
    for _, blob, _ in rows:
        if blob and len(blob) % 4 == 0:
            return len(blob) // 4
    return _DIM


def build_embedding_map(
    rows: list[tuple[int, bytes, str]],
    progress: BuildProgress | None = None,
    clustering_method: str = "kmeans",
    max_clusters: int = _DEFAULT_MAX_CLUSTERS,
) -> dict[str, Any]:
    """Compute a 3-D embedding map from raw CLIP or SigLIP 2 embedding rows.

    Args:
        rows: List of ``(asset_id, embedding_blob, relpath)`` tuples as
            returned by
            :func:`takeout_rater.db.queries.load_image_embeddings_with_relpaths`.
        progress: Receives the current step and UMAP epoch, and can cancel
            the build.
        clustering_method: ``"kmeans"`` or ``"hdbscan"``.
        max_clusters: Maximum number of non-noise clusters to show.

    Returns:
        A dict with keys ``"points"``, ``"clusters"``, ``"total"`` and
        ``"params"`` as described in the module docstring.  Returns an
        empty-result dict when *rows* is empty.

    Raises:
        BuildCancelled: When *progress* reports a cancel request.
    """
    params = _check_params(clustering_method, max_clusters)
    if not rows:
        return _empty_map(params)
    if progress is None:
        progress = BuildProgress(n=len(rows), clustering_method=clustering_method)

    from takeout_rater.db.queries import blobs_to_matrix

    dim = _infer_embedding_dim(rows)
    mat = blobs_to_matrix([blob for _, blob, _ in rows], dim=dim)
    # Rounded before clustering, so that recluster_embedding_map(), which only
    # has the rounded coordinates, gives the same clusters as a full build.
    coords = _project(mat, progress).round(_COORD_DECIMALS)
    return _assemble([r[0] for r in rows], [r[2] for r in rows], coords, params, progress)


def recluster_embedding_map(
    previous: dict[str, Any],
    progress: BuildProgress | None = None,
    clustering_method: str = "kmeans",
    max_clusters: int = _DEFAULT_MAX_CLUSTERS,
) -> dict[str, Any]:
    """Return *previous* with new clusters, keeping its 3-D coordinates.

    Skips PCA and UMAP, which take most of the time and do not depend on the
    clustering settings.  *previous* is not modified.
    """
    import numpy as np

    params = _check_params(clustering_method, max_clusters)
    old = previous["points"]
    if not old:
        return _empty_map(params)
    if progress is None:
        progress = BuildProgress(CLUSTER_ONLY, len(old), clustering_method)
    coords = np.array([(p["x"], p["y"], p["z"]) for p in old], dtype=float)
    return _assemble(
        [p["asset_id"] for p in old], [p["relpath"] for p in old], coords, params, progress
    )

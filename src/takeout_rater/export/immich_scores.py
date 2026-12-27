"""Send scores to an Immich server that runs the takeout-rater add-on.

The add-on (``immich-addon/`` in this repository) gives Immich a table for
scores, a Ratings page and a small API.  Photos are matched by content: Immich
stores the SHA-1 of every uploaded file, takeout-rater only SHA-256, so the
first send has to read every scored photo.  The hashes are kept in
``asset_sha1`` for the next time.
"""

from __future__ import annotations

import json
import math
import sqlite3
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from takeout_rater.indexing.hashing import sha1_files
from takeout_rater.scoring.scorers.base import ScorerSpec

#: Photos per request.  With 40 scores each, that is about 300 KB.
_BATCH_SIZE = 500
_TIMEOUT_SECONDS = 120
_NOT_THE_ADDON = "The answer did not come from an Immich server with the takeout-rater add-on."


class ImmichSendError(RuntimeError):
    """The scores could not be sent; the message is meant for the user."""


@dataclass(frozen=True)
class SendResult:
    """What one send did.

    Attributes:
        photos: Scored photos in the library.
        processed: Photos handled before the end or a cancellation.
        matched: Photos that Immich has, and whose scores it stored.
        unreadable: Photos whose file could not be read.
        metrics: Number of different scores.
        cancelled: Whether the send stopped early.
    """

    photos: int
    processed: int = 0
    matched: int = 0
    unreadable: int = 0
    metrics: int = 0
    cancelled: bool = False


def normalize_server_url(url: str) -> str:
    """Turn what people paste (``nas:2283``, ``http://nas:2283/photos``) into the server's address.

    Raises:
        ImmichSendError: If there is no usable address in *url*.
    """
    url = url.strip()
    if "://" not in url:
        url = f"http://{url}"
    parts = None
    try:
        parts = urlsplit(url)
        valid = parts.scheme in ("http", "https") and parts.hostname and parts.port != 0
    except ValueError:
        valid = False
    if not valid or parts is None:
        raise ImmichSendError("Enter the address of your Immich server, like http://nas:2283.")
    return f"{parts.scheme}://{parts.netloc}"


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """Report redirects as errors: following one would hand the API key to another server."""

    def redirect_request(
        self,
        req: Any,
        fp: Any,
        code: Any,
        msg: Any,
        headers: Any,
        newurl: Any,
    ) -> None:
        return None


class ImmichClient:
    """The few add-on endpoints that sending needs.

    Raises:
        ImmichSendError: If the address or the API key cannot be right.
    """

    def __init__(self, server_url: str, api_key: str) -> None:
        self._base = f"{normalize_server_url(server_url)}/api/rater"
        self._api_key = api_key.strip()
        if not (self._api_key.isascii() and self._api_key.isalnum()):
            raise ImmichSendError("Enter an API key from Immich (Account Settings → API Keys).")
        self._opener = urllib.request.build_opener(_NoRedirects)

    def check(self) -> None:
        """Raise :class:`ImmichSendError` unless the add-on answers."""
        if "metrics" not in self._request("GET", "/metrics"):
            raise ImmichSendError(_NOT_THE_ADDON)

    def put_metrics(self, metrics: list[dict]) -> None:
        """Create or update the descriptions of the scores."""
        self._request("PUT", "/metrics", {"metrics": metrics})

    def put_scores(self, metric_keys: list[str], assets: list[dict]) -> int:
        """Store scores and return how many of the photos Immich has."""
        reply = self._request("PUT", "/scores", {"metrics": metric_keys, "assets": assets})
        return int(reply["matched"])

    def _request(self, method: str, path: str, body: dict | None = None) -> dict:
        headers = {"Accept": "application/json", "x-api-key": self._api_key}
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body, allow_nan=False).encode()
        request = urllib.request.Request(
            f"{self._base}{path}", data=data, headers=headers, method=method
        )
        try:
            with self._opener.open(request, timeout=_TIMEOUT_SECONDS) as response:
                content = response.read()
            reply = json.loads(content) if content else {}
        except urllib.error.HTTPError as exc:
            raise ImmichSendError(self._explain(exc)) from exc
        except (urllib.error.URLError, OSError) as exc:
            reason = getattr(exc, "reason", None) or exc
            raise ImmichSendError(f"Could not reach the Immich server: {reason}") from exc
        except (ValueError, UnicodeError) as exc:
            raise ImmichSendError(_NOT_THE_ADDON) from exc
        if not isinstance(reply, dict):
            raise ImmichSendError(_NOT_THE_ADDON)
        return reply

    @staticmethod
    def _explain(exc: urllib.error.HTTPError) -> str:
        if exc.code == 401:
            return "Immich did not accept the API key."
        if exc.code == 403:
            return "The API key needs the permissions asset.read and asset.update."
        if exc.code == 404:
            return "This server does not have the takeout-rater add-on for Immich."
        if 300 <= exc.code < 400:
            target = exc.headers.get("Location", "another address")
            return f"The server redirects to {target}. Enter that address instead."
        try:
            detail = json.loads(exc.read()).get("message")
        except (ValueError, AttributeError, OSError):
            detail = None
        return f"Immich answered with an error ({exc.code}): {detail or exc.reason}"


def _describe_metrics(specs: Iterable[ScorerSpec], stored: set[str]) -> list[dict]:
    """Metric descriptions for the add-on, for the scores in *stored*.

    Names only mention the variant or metric when the scorer has several.
    """
    metrics = []
    for spec in specs:
        for variant in spec.variants:
            variant_metrics = spec.metrics_for_variant(variant.variant_id)
            for metric in variant_metrics:
                key = f"{spec.scorer_id}:{variant.variant_id}:{metric.key}"
                if key not in stored:
                    continue
                name = [spec.display_name]
                if len(spec.variants) > 1 and variant.display_name != metric.display_name:
                    name.append(variant.display_name)
                if len(variant_metrics) > 1:
                    name.append(metric.display_name)
                metrics.append(
                    {
                        "key": key,
                        "name": " – ".join(name),
                        "description": metric.description
                        or variant.description
                        or spec.description,
                        "min": metric.min_value,
                        "max": metric.max_value,
                        "higherIsBetter": metric.higher_is_better,
                    }
                )
    return metrics


def _marks(values: tuple) -> str:
    return ",".join("?" * len(values))


def _with_sha1(
    conn: sqlite3.Connection,
    photos_root: Path,
    asset_ids: tuple[int, ...],
    should_cancel: Callable[[], bool],
) -> Iterator[tuple[int, str, str | None]]:
    """Yield ``(asset_id, relpath, sha1)``, reading only files without a stored hash."""
    rows = conn.execute(
        "SELECT a.id, a.relpath, a.sha256, h.sha1 FROM assets a"
        " LEFT JOIN asset_sha1 h ON h.asset_id = a.id AND h.sha256 = a.sha256"
        f" WHERE a.id IN ({_marks(asset_ids)}) ORDER BY a.id",
        asset_ids,
    ).fetchall()
    sha256_by_id = {row[0]: row[2] for row in rows}
    unknown = []
    for asset_id, relpath, _, sha1 in rows:
        if sha1:
            yield asset_id, relpath, sha1
        else:
            unknown.append((asset_id, relpath))
    computed = []
    for asset_id, relpath, sha1 in sha1_files(unknown, photos_root, should_cancel):
        if sha1 and sha256_by_id[asset_id]:
            computed.append((asset_id, sha256_by_id[asset_id], sha1))
        yield asset_id, relpath, sha1
    conn.executemany(
        "INSERT OR REPLACE INTO asset_sha1 (asset_id, sha256, sha1) VALUES (?, ?, ?)", computed
    )
    conn.commit()


def send_scores(
    conn: sqlite3.Connection,
    photos_root: Path,
    client: ImmichClient,
    specs: Iterable[ScorerSpec],
    *,
    on_progress: Callable[[int, int, str], None] | None = None,
    should_cancel: Callable[[], bool] = lambda: False,
) -> SendResult:
    """Send every stored score to Immich.

    Sending again updates changed scores.  Scores of photos that Immich does
    not have are left out.  The library is only changed by the hash cache.

    Args:
        conn: Open library database connection.
        photos_root: Folder that asset paths are relative to.
        client: Connection to the Immich server.
        specs: Specs of the known scorers; scores of other scorers are not sent.
        on_progress: Optional callback ``(done, total, current relpath)``.
        should_cancel: Polled between files and requests.

    Raises:
        ImmichSendError: If there is nothing to send or the server refuses.
    """
    stored = {
        ":".join(row)
        for row in conn.execute(
            "SELECT DISTINCT scorer_id, variant_id, metric_key FROM asset_scores"
        )
    }
    metrics = _describe_metrics(specs, stored)
    if not metrics:
        raise ImmichSendError("There are no scores yet. Run some scorers first.")
    client.check()
    client.put_metrics(metrics)

    keys = [metric["key"] for metric in metrics]
    position = {key: index for index, key in enumerate(keys)}
    asset_ids = [
        row[0]
        for row in conn.execute("SELECT DISTINCT asset_id FROM asset_scores ORDER BY asset_id")
    ]
    processed = matched = unreadable = 0

    def result(cancelled: bool) -> SendResult:
        return SendResult(len(asset_ids), processed, matched, unreadable, len(keys), cancelled)

    if on_progress:
        on_progress(0, len(asset_ids), "")
    for batch in batched(asset_ids, _BATCH_SIZE):
        values: dict[int, list[float | None]] = {}
        for asset_id, *key, value in conn.execute(
            "SELECT asset_id, scorer_id, variant_id, metric_key, value FROM asset_scores"
            f" WHERE asset_id IN ({_marks(batch)})",
            batch,
        ):
            index = position.get(":".join(key))
            if index is not None and math.isfinite(value):
                values.setdefault(asset_id, [None] * len(keys))[index] = value

        assets = []
        for done, (asset_id, relpath, sha1) in enumerate(
            _with_sha1(conn, photos_root, batch, should_cancel), start=1
        ):
            if sha1 is None:
                unreadable += 1
            elif asset_id in values:
                assets.append({"checksum": sha1, "values": values[asset_id]})
            if on_progress:
                on_progress(processed + done, len(asset_ids), relpath)
        if should_cancel():
            return result(cancelled=True)
        if assets:
            matched += client.put_scores(keys, assets)
        processed += len(batch)
    return result(cancelled=False)

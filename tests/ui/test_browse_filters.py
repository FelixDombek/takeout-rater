"""Filename and excluded-folder filters on the Assets page."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from takeout_rater.db.queries import (
    FileFilter,
    PageCursor,
    SortCriterion,
    add_excluded_folder,
    count_assets,
    count_assets_deduped,
    count_assets_multi_sort,
    count_assets_newer_than,
    count_assets_with_score,
    list_assets,
    list_assets_by_score,
    list_assets_deduped,
    list_assets_multi_sort,
    list_excluded_folders,
    remove_excluded_folder,
)
from takeout_rater.db.schema import CURRENT_SCHEMA_VERSION, migrate
from takeout_rater.ui.app import create_app

# (relpath, favorited); taken_at rises with the position, so ids are oldest first.
_PHOTOS = [
    ("Photos from 2019/IMG_2019_a.jpg", 1),
    ("Photos from 2019/IMG_2019_b.JPG", 0),
    ("Photos from 2019/Trip/pano (1).jpg", 0),
    ("Photos from 2019 extra/screenshot.png", 0),
    ("Album_1/img_2020.jpg", 1),
    ("root.jpg", 0),
]


@pytest.fixture()
def db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    migrate(conn)
    for i, (relpath, fav) in enumerate(_PHOTOS, start=1):
        filename = relpath.rsplit("/", 1)[-1]
        conn.execute(
            "INSERT INTO assets (id, relpath, filename, ext, favorited, taken_at, sha256, indexed_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, 0)",
            (i, relpath, filename, Path(filename).suffix.lower(), fav, 1_600_000_000 + i, f"s{i}"),
        )
        conn.execute(
            "INSERT INTO asset_scores (asset_id, scorer_id, variant_id, metric_key, value)"
            " VALUES (?, 's', 'v', 'm', ?)",
            (i, float(i)),
        )
    # Photo 6 also exists as a duplicate file inside an album folder.
    conn.execute(
        "INSERT INTO asset_paths (asset_id, relpath, indexed_at) VALUES (6, 'Dupes/root.jpg', 0)"
    )
    conn.commit()
    return conn


@pytest.fixture()
def client(db: sqlite3.Connection, tmp_path: Path) -> TestClient:
    return TestClient(create_app(tmp_path, db, db_root=tmp_path))


def _shown(html: str) -> list[int]:
    return [int(x) for x in re.findall(r'data-lb-id="(\d+)"', html)]


# ── queries ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        (FileFilter(name_regex=r"^img_\d{4}"), {1, 2, 5}),
        (FileFilter(name_regex=r"^img_\d{4}", invert=True), {3, 4, 6}),
        (FileFilter(name_regex=r" \(1\)"), {3}),
        (FileFilter(name_regex=r"2019/"), set()),  # the filename, not the path
        (FileFilter(exclude_folders=True), {4, 5}),
        (FileFilter(name_regex="png$", invert=True, exclude_folders=True), {5}),
    ],
)
def test_every_query_applies_the_filter(
    db: sqlite3.Connection, files: FileFilter, expected: set[int]
) -> None:
    add_excluded_folder(db, "Photos from 2019")  # not "Photos from 2019 extra"
    add_excluded_folder(db, "Dupes")  # hides photo 6 through its duplicate path
    crit = [SortCriterion("s", "v", "m"), SortCriterion("s", "v", "m")]
    after = PageCursor("after", 1_700_000_000, 0)
    n = len(expected)

    assert {a.id for a in list_assets(db, files=files)} == expected
    assert {a.id for a in list_assets(db, files=files, cursor=after)} == expected
    assert {a.id for a in list_assets_deduped(db, files=files)} == expected
    assert {a.id for a in list_assets_deduped(db, files=files, cursor=after)} == expected
    assert {a.id for a, _ in list_assets_by_score(db, "s", "m", "v", files=files)} == expected
    assert {a.id for a, _ in list_assets_multi_sort(db, crit, files=files)} == expected
    assert count_assets(db, files=files) == n
    assert count_assets_deduped(db, files=files) == n
    assert count_assets_with_score(db, "s", "m", "v", files=files) == n
    assert count_assets_multi_sort(db, crit, files=files) == n
    assert count_assets_newer_than(db, 0, files=files) == n
    assert count_assets_newer_than(db, 0, files=files, deduped=True) == n


def test_excluded_folder_list(db: sqlite3.Connection) -> None:
    add_excluded_folder(db, "b/c/")
    add_excluded_folder(db, "b/c")
    add_excluded_folder(db, "a")
    assert list_excluded_folders(db) == ["a", "b/c"]
    assert remove_excluded_folder(db, "a") is True
    assert remove_excluded_folder(db, "a") is False
    with pytest.raises(ValueError):
        add_excluded_folder(db, "/")


def test_wildcard_characters_in_folder_names_are_literal(db: sqlite3.Connection) -> None:
    add_excluded_folder(db, "Album%1")
    assert count_assets(db, files=FileFilter(exclude_folders=True)) == len(_PHOTOS)


def test_migration_21_adds_excluded_folders() -> None:
    conn = sqlite3.connect(":memory:")
    migrate(conn)
    conn.executescript("DROP TABLE excluded_folders; PRAGMA user_version = 20;")
    migrate(conn)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == CURRENT_SCHEMA_VERSION
    assert list_excluded_folders(conn) == []


# ── web UI ───────────────────────────────────────────────────────────────────


def test_browse_filename_filter(client: TestClient) -> None:
    html = client.get("/assets", params={"name": r"^img_\d+"}).text
    assert _shown(html) == [5, 2, 1]
    assert "3 unique photos" in html
    html = client.get("/assets", params={"name": r"^img_\d+", "name_not": "1"}).text
    assert _shown(html) == [6, 4, 3]
    assert re.search(r'id="filter-name-not"[^>]* checked', html)


def test_filename_filter_combines_with_favorites_and_partial(client: TestClient) -> None:
    params = {"name": "2019", "favorited": "1", "partial": "1"}
    assert _shown(client.get("/assets", params=params).text) == [1]


def test_invalid_regex_is_reported_and_ignored(client: TestClient) -> None:
    resp = client.get("/assets", params={"name": "img_("})
    assert resp.status_code == 200
    assert "Not a valid regex" in resp.text
    assert 'value="img_("' in resp.text
    assert len(_shown(resp.text)) == len(_PHOTOS)


def test_runaway_regex_times_out_and_is_reported(
    client: TestClient, db: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    from takeout_rater.db import queries

    monkeypatch.setattr(queries, "NAME_REGEX_TIMEOUT", 0.2)
    monkeypatch.setattr(queries, "_slow_name_regexes", set())
    db.execute("UPDATE assets SET filename = ? WHERE id = 1", ("a" * 60 + ".jpg",))
    db.commit()
    params = {"name": "(a|aa)+$"}  # exponential backtracking
    resp = client.get("/assets", params=params)
    assert resp.status_code == 200
    assert "takes too long" in resp.text
    assert len(_shown(resp.text)) == len(_PHOTOS)
    # Follow-up requests ignore the expression right away, without a redirect.
    partial = client.get("/assets", params={**params, "partial": "1"}, follow_redirects=False)
    assert partial.status_code == 200


def test_no_match_message(client: TestClient) -> None:
    html = client.get("/assets", params={"name": "nothing"}).text
    assert "No photos match the filters" in html
    assert "No photos indexed yet" not in html


def test_excluded_folders_api_and_browse(client: TestClient) -> None:
    resp = client.post("/api/excluded-folders", json={"path": "Photos from 2019"})
    assert resp.status_code == 201
    assert resp.json() == {"folders": ["Photos from 2019"]}
    html = client.get("/assets").text
    assert _shown(html) == [6, 5, 4]
    assert "1 folder excluded" in html
    assert 'data-exclude-dir="Photos from 2019" aria-pressed="true"' in html

    assert client.request(
        "DELETE", "/api/excluded-folders", params={"path": "Photos from 2019"}
    ).json() == {"folders": []}
    assert len(_shown(client.get("/assets").text)) == len(_PHOTOS)


def test_excluded_folders_api_errors(client: TestClient) -> None:
    assert client.post("/api/excluded-folders", json={"path": ""}).status_code == 422
    assert client.delete("/api/excluded-folders?path=nope").status_code == 404


@pytest.mark.parametrize("url", ["/assets/6", "/assets/6?partial=1"])
def test_detail_has_a_button_per_path_with_a_folder(client: TestClient, url: str) -> None:
    client.post("/api/excluded-folders", json={"path": "Dupes"})
    buttons = re.findall(r'data-exclude-dir="([^"]*)"\s+aria-pressed="(\w+)"', client.get(url).text)
    assert buttons == [("Dupes", "true")]  # root.jpg itself lies in no folder


def test_timeline_seek_uses_the_filters(client: TestClient, db: sqlite3.Connection) -> None:
    for i in range(100, 200):
        db.execute(
            "INSERT INTO assets (id, relpath, filename, ext, taken_at, indexed_at)"
            " VALUES (?, ?, ?, '.jpg', ?, 0)",
            (i, f"Bulk/{i}.jpg", f"{i}.jpg", 1_700_000_000 + i),
        )
    db.commit()
    seek = {"timestamp": 1_600_000_003}
    assert client.get("/api/timeline/seek", params=seek).json() == {"page": 3}
    seek_name = {**seek, "name": "^1", "name_not": "1"}
    assert client.get("/api/timeline/seek", params=seek_name).json() == {"page": 1}
    client.post("/api/excluded-folders", json={"path": "Bulk"})
    assert client.get("/api/timeline/seek", params=seek).json() == {"page": 1}


def test_sorting_by_score_does_not_turn_duplicates_on(client: TestClient) -> None:
    """The Apply button must take ``dedupe`` from the URL, not from the sorted view."""
    html = client.get("/assets?sort_by=simple:blur:sharpness").text
    assert 'if (current.get("dedupe") === "0") params.set("dedupe", "0");' in html
    assert html.count('params.set("dedupe", "0")') == 1


def test_page_past_the_end_redirects_to_the_last_page(client: TestClient) -> None:
    resp = client.get("/assets?page=9&name=2019", follow_redirects=False)
    assert resp.status_code == 307
    assert resp.headers["location"].endswith("/assets?name=2019&page=1")

"""Tests for Filesystem Mode: folder tree API, folder filtering, and Browse UI."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from fastapi.testclient import TestClient

from takeout_rater.db.connection import open_library_db
from takeout_rater.db.queries import (
    add_excluded_folder,
    list_folder_tree,
    upsert_asset,
)
from takeout_rater.ui.app import create_app


def _seed_tree_db(tmp_path: Path) -> tuple[sqlite3.Connection, dict[str, int]]:
    conn = open_library_db(tmp_path)
    now = int(time.time())

    def _add(relpath: str, sha: str, *, taken_at: int, favorited: int = 0) -> int:
        return upsert_asset(
            conn,
            {
                "relpath": relpath,
                "filename": relpath.rsplit("/", 1)[-1],
                "ext": ".jpg",
                "size_bytes": 123,
                "sha256": sha,
                "taken_at": taken_at,
                "favorited": favorited,
                "indexed_at": now,
            },
        )

    ids: dict[str, int] = {}
    ids["root"] = _add("root_photo.jpg", "sha_root", taken_at=1_700_000_010)
    ids["trips_direct"] = _add("Trips/overview.jpg", "sha_trips_direct", taken_at=1_700_000_020)
    ids["kyoto"] = _add(
        "Trips/Japan/Kyoto/shrine.jpg", "sha_kyoto", taken_at=1_700_000_030, favorited=1
    )
    ids["tokyo"] = _add("Trips/Japan/Tokyo/tower.jpg", "sha_tokyo", taken_at=1_700_000_040)
    # Duplicate alias of kyoto photo inside a second folder (same SHA-256).
    alias_id = _add("Albums/Best/shrine.jpg", "sha_kyoto", taken_at=1_700_000_030, favorited=1)
    assert alias_id == ids["kyoto"]
    # Second alias of kyoto photo inside a sibling subfolder under Trips/Japan to verify deduped total_count.
    alias_id2 = _add("Trips/Japan/Favorites/shrine.jpg", "sha_kyoto", taken_at=1_700_000_030)
    assert alias_id2 == ids["kyoto"]

    ids["hidden"] = _add("Private/secret.jpg", "sha_hidden", taken_at=1_700_000_050)
    return conn, ids


def test_list_folder_tree_includes_aliases_dedupes_counts_and_respects_exclusions(
    tmp_path: Path,
) -> None:
    conn, _ids = _seed_tree_db(tmp_path)
    add_excluded_folder(conn, "Private")

    tree = list_folder_tree(conn, exclude_folders=True)
    assert tree["root_direct_count"] == 1
    # Unique non-excluded assets: root, trips_direct, kyoto, tokyo = 4
    assert tree["root_total_count"] == 4

    top = {n["name"]: n for n in tree["folders"]}
    assert set(top.keys()) == {"Albums", "Trips"}  # Private excluded

    albums = top["Albums"]
    assert albums["direct_count"] == 0
    assert albums["total_count"] == 1
    assert albums["children"][0]["path"] == "Albums/Best"
    assert albums["children"][0]["direct_count"] == 1

    trips = top["Trips"]
    assert trips["direct_count"] == 1
    # Unique assets under Trips: trips_direct + kyoto (present in Kyoto & Favorites) + tokyo = 3
    assert trips["total_count"] == 3
    japan = trips["children"][0]
    assert japan["path"] == "Trips/Japan"
    assert japan["direct_count"] == 0
    assert japan["total_count"] == 2  # kyoto + tokyo (not double-counted!)
    assert [c["name"] for c in japan["children"]] == ["Favorites", "Kyoto", "Tokyo"]
    conn.close()


def test_assets_folders_api_and_browse_folder_filtering(tmp_path: Path) -> None:
    photos_dir = tmp_path / "MyPhotos"
    photos_dir.mkdir()
    conn, ids = _seed_tree_db(tmp_path)
    add_excluded_folder(conn, "Private")

    app = create_app(photos_dir, conn, db_root=tmp_path)
    client = TestClient(app)

    # 1) Folder tree endpoint
    r_tree = client.get("/api/assets/folders")
    assert r_tree.status_code == 200
    payload = r_tree.json()
    assert payload["root_label"] == "MyPhotos"
    assert payload["root_direct_count"] == 1
    assert payload["root_total_count"] == 4

    # 2) Recursive folder filter (default subfolders=1)
    r_trips_rec = client.get("/assets?view=fs&folder=Trips&range_start=0&range_end=100")
    assert r_trips_rec.status_code == 200
    assert set(r_trips_rec.json()["asset_ids"]) == {
        ids["trips_direct"],
        ids["kyoto"],
        ids["tokyo"],
    }

    # 3) Direct-only folder filter (subfolders=0)
    r_trips_dir = client.get(
        "/assets?view=fs&folder=Trips&subfolders=0&range_start=0&range_end=100"
    )
    assert r_trips_dir.json()["asset_ids"] == [ids["trips_direct"]]

    # 4) Root direct-only filter (view=fs, no folder, subfolders=0)
    r_root_dir = client.get("/assets?view=fs&subfolders=0&range_start=0&range_end=100")
    assert r_root_dir.json()["asset_ids"] == [ids["root"]]

    # 5) Alias folder matches canonical asset
    r_alias = client.get("/assets?view=fs&folder=Albums/Best&range_start=0&range_end=100")
    assert r_alias.json()["asset_ids"] == [ids["kyoto"]]

    # 6) Combines with sidebar filters (favorited=1)
    r_fav = client.get("/assets?view=fs&folder=Trips&favorited=1&range_start=0&range_end=100")
    assert r_fav.json()["asset_ids"] == [ids["kyoto"]]

    # 7) Timeline seek respects folder filter, including root direct-only (view=fs&subfolders=0)
    r_seek = client.get("/api/timeline/seek?timestamp=1700000025&folder=Trips/Japan")
    assert r_seek.status_code == 200
    assert r_seek.json()["page"] == 1

    # Add 55 newer photos inside a subfolder so root-only seek vs all-photos seek return different pages.
    now = int(time.time())
    for i in range(55):
        upsert_asset(
            conn,
            {
                "relpath": f"Subfolder/newer_{i:03d}.jpg",
                "filename": f"newer_{i:03d}.jpg",
                "ext": ".jpg",
                "size_bytes": 100,
                "sha256": f"sha_newer_{i:03d}",
                "taken_at": 1_800_000_000 + i,
                "indexed_at": now,
            },
        )
    # Without subfolders=0, 55+ newer photos push root_photo (ts=1700000010) to page 2.
    assert client.get("/api/timeline/seek?timestamp=1700000010&view=fs").json()["page"] == 2
    # With view=fs&subfolders=0 (root direct-only, no folder param), 0 newer root photos -> page 1!
    assert (
        client.get("/api/timeline/seek?timestamp=1700000010&view=fs&subfolders=0").json()["page"]
        == 1
    )
    conn.close()


def test_browse_ui_toggles_between_grid_and_filesystem_mode(tmp_path: Path) -> None:
    photos_dir = tmp_path / "MyPhotos"
    photos_dir.mkdir()
    conn, _ids = _seed_tree_db(tmp_path)

    app = create_app(photos_dir, conn, db_root=tmp_path)
    client = TestClient(app)

    # Default grid mode: shows toggle, no secondary folder tree sidebar.
    r_grid = client.get("/assets")
    assert r_grid.status_code == 200
    assert 'id="view-mode-grid"' in r_grid.text
    assert 'id="view-mode-fs"' in r_grid.text
    assert 'id="fs-tree-sidebar"' not in r_grid.text

    # Filesystem mode: renders secondary tree sidebar, subfolder toggle, and breadcrumb.
    r_fs = client.get("/assets?view=fs&folder=Trips/Japan")
    assert r_fs.status_code == 200
    assert 'id="fs-tree-sidebar"' in r_fs.text
    assert 'id="fs-include-subfolders"' in r_fs.text
    assert 'id="fs-tree-filter"' in r_fs.text
    assert 'data-folder="Trips" onclick="selectFsFolder(this.dataset.folder)"' in r_fs.text
    assert "Trips" in r_fs.text and "Japan" in r_fs.text
    assert "shrine.jpg" in r_fs.text
    assert "tower.jpg" in r_fs.text
    assert "root_photo.jpg" not in r_fs.text
    conn.close()


def test_assets_folders_cache_hits_and_invalidates_on_changes(tmp_path: Path, monkeypatch) -> None:
    import takeout_rater.api.assets as assets_mod

    photos_dir = tmp_path / "MyPhotos"
    photos_dir.mkdir()
    conn, _ids = _seed_tree_db(tmp_path)
    app = create_app(photos_dir, conn, db_root=tmp_path)
    client = TestClient(app)

    calls = 0
    real_fn = assets_mod.list_folder_tree

    def counting_tree(c, *, exclude_folders: bool = True):
        nonlocal calls
        calls += 1
        return real_fn(c, exclude_folders=exclude_folders)

    monkeypatch.setattr(assets_mod, "list_folder_tree", counting_tree)

    # First call computes the tree; second call hits the server cache.
    r1 = client.get("/api/assets/folders")
    r2 = client.get("/api/assets/folders")
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json() == r2.json()
    assert calls == 1

    # Adding an excluded folder invalidates the cache immediately.
    add_excluded_folder(conn, "Private")
    r3 = client.get("/api/assets/folders")
    assert r3.status_code == 200
    assert calls == 2
    assert r3.json()["root_total_count"] == 4

    # Adding a new photo also invalidates the cache immediately.
    upsert_asset(
        conn,
        {
            "relpath": "NewFolder/fresh.jpg",
            "filename": "fresh.jpg",
            "ext": ".jpg",
            "size_bytes": 100,
            "sha256": "sha_fresh",
            "indexed_at": int(time.time()),
        },
    )
    r4 = client.get("/api/assets/folders")
    assert r4.status_code == 200
    assert calls == 3
    assert r4.json()["root_total_count"] == 5
    conn.close()

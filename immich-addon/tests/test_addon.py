"""Tests of the add-on against a running, empty Immich. See the README for how to run them.

They create an admin and photos, so never point them at an Immich that you use.
"""

from __future__ import annotations

import hashlib
import io
import os
import time
import uuid

import httpx
import pytest
from PIL import Image

SERVER = os.environ.get("IMMICH_TEST_URL", "http://127.0.0.1:2283")
AESTHETIC = {
    "key": "aesthetic:v2:aesthetic",
    "name": "Aesthetic Score",
    "description": "How good it looks",
    "min": 0,
    "max": 10,
    "higherIsBetter": True,
}
NOISE = {**AESTHETIC, "key": "simple:noise:noise", "name": "Noise", "max": 100}
NOISE["higherIsBetter"] = False


class User:
    """A signed-in Immich user."""

    def __init__(self, email: str) -> None:
        self.http = httpx.Client(base_url=f"{SERVER}/api", timeout=60)
        login = self.call("POST", "/auth/login", json={"email": email, "password": "password"})
        self.id = login["userId"]
        self.http.headers["Authorization"] = f"Bearer {login['accessToken']}"
        self.http.cookies.clear()

    def call(self, method: str, path: str, status: int | None = None, **kwargs: object):
        response = self.http.request(method, path, **kwargs)
        if status is None:
            assert response.is_success, response.text
        else:
            assert response.status_code == status, response.text
        return response.json() if response.content else None

    def upload(self, name: str, color: str, taken: str) -> tuple[str, str]:
        """Upload a small picture; returns its id and SHA-1."""
        buffer = io.BytesIO()
        exif = Image.Exif()
        exif[0x0132] = taken
        exif.get_ifd(0x8769)[0x9003] = taken
        Image.new("RGB", (320, 240), color).save(buffer, "JPEG", exif=exif)
        content = buffer.getvalue()
        asset = self.call(
            "POST",
            "/assets",
            files={"assetData": (name, content, "image/jpeg")},
            data={
                "fileCreatedAt": "2024-01-01T00:00:00.000Z",
                "fileModifiedAt": "2024-01-01T00:00:00.000Z",
                "filename": name,
            },
        )
        return asset["id"], hashlib.sha1(content).hexdigest()

    def search(self, **body: object) -> dict:
        return self.call("POST", "/rater/search", json=body)

    def names(self, **body: object) -> list[str]:
        return [item["originalFileName"] for item in self.search(**body)["items"]]

    def send(self, scores: dict[str, tuple[float | None, float | None]]) -> int:
        self.call("PUT", "/rater/metrics", json={"metrics": [AESTHETIC, NOISE]})
        assets = [{"checksum": sha1, "values": values} for sha1, values in scores.items()]
        body = {"metrics": [AESTHETIC["key"], NOISE["key"]], "assets": assets}
        return self.call("PUT", "/rater/scores", json=body)["matched"]


@pytest.fixture(scope="session")
def admin() -> User:
    deadline = time.monotonic() + 120
    while True:
        try:
            if httpx.get(f"{SERVER}/api/server/ping").is_success:
                break
        except httpx.TransportError:
            pass
        assert time.monotonic() < deadline, "Immich did not start"
        time.sleep(1)
    body = {"email": "admin@example.com", "password": "password", "name": "Admin"}
    signup = httpx.post(f"{SERVER}/api/auth/admin-sign-up", json=body)
    assert signup.is_success, f"These tests need an empty Immich: {signup.text}"
    return User(body["email"])


@pytest.fixture(scope="session")
def photos(admin: User) -> dict[str, tuple[str, str]]:
    """Photos a to d: only a, b and c have scores, and b has no noise."""
    colors = ["red", "green", "blue", "yellow"]
    photos = {
        name: admin.upload(f"{name}.jpg", color, f"202{index}:05:01 12:00:00")
        for index, (name, color) in enumerate(zip("abcd", colors, strict=True))
    }
    # the dates come from a background job
    for _ in range(60):
        items = admin.search()["items"]
        if sorted(item["localDateTime"][:4] for item in items) == ["2020", "2021", "2022", "2023"]:
            break
        time.sleep(1)
    else:
        raise AssertionError("Immich did not read the dates")
    sent = {
        photos["a"][1]: (5.5, 10),
        photos["b"][1]: (7.25, None),
        photos["c"][1]: (5.5, 90),
        "0" * 40: (1, 1),
    }
    assert admin.send(sent) == 3
    return photos


BY_AESTHETIC = {"metric": AESTHETIC["key"], "direction": "desc"}


def test_metrics(admin: User, photos: dict) -> None:
    assert admin.call("GET", "/rater/metrics") == {"metrics": [AESTHETIC, NOISE]}


def test_scores_of_a_photo(admin: User, photos: dict) -> None:
    scores = admin.call("GET", f"/rater/assets/{photos['a'][0]}")["scores"]
    assert scores == [{**AESTHETIC, "value": 5.5}, {**NOISE, "value": 10}]
    assert admin.call("GET", f"/rater/assets/{photos['d'][0]}") == {"scores": []}


def test_newest_first_without_an_order(admin: User, photos: dict) -> None:
    assert admin.names() == ["d.jpg", "c.jpg", "b.jpg", "a.jpg"]


def test_sort_by_several_scores(admin: User, photos: dict) -> None:
    noise = {"metric": NOISE["key"]}
    up = [BY_AESTHETIC, {**noise, "direction": "asc"}]
    down = [BY_AESTHETIC, {**noise, "direction": "desc"}]
    assert admin.names(orderBy=up) == ["b.jpg", "a.jpg", "c.jpg"]
    assert admin.names(orderBy=down) == ["b.jpg", "c.jpg", "a.jpg"]


def test_ranges(admin: User, photos: dict) -> None:
    aesthetic = {"metric": AESTHETIC["key"], "gte": 5.5, "lte": 7}
    assert admin.names(scores=[aesthetic]) == ["c.jpg", "a.jpg"]
    noise = {"metric": NOISE["key"], "lte": 50}
    assert admin.names(scores=[aesthetic, noise]) == ["a.jpg"]
    assert admin.names(scores=[{"metric": "unknown"}]) == []


def test_paging(admin: User, photos: dict) -> None:
    first = admin.search(orderBy=[BY_AESTHETIC], size=2)
    assert (len(first["items"]), first["nextOffset"], first["total"]) == (2, 2, 3)
    second = admin.search(orderBy=[BY_AESTHETIC], size=2, offset=2)
    assert (len(second["items"]), second["nextOffset"], second["total"]) == (1, None, None)
    ids = {item["id"] for item in first["items"] + second["items"]}
    assert ids == {photos[name][0] for name in "abc"}


def test_with_immich_filters(admin: User, photos: dict) -> None:
    album = admin.call(
        "POST", "/albums", json={"albumName": "Best", "assetIds": [photos["a"][0], photos["d"][0]]}
    )
    in_album = {"albumIds": {"any": [album["id"]]}}
    assert admin.names(filter=in_album, orderBy=[BY_AESTHETIC]) == ["a.jpg"]
    since = {"takenAt": {"gte": "2021-01-01T00:00:00.000Z"}}
    assert admin.names(filter=since, orderBy=[BY_AESTHETIC]) == ["b.jpg", "c.jpg"]
    assert admin.names(filter={"originalFileName": {"like": "B.jp"}}) == ["b.jpg"]


def search_page(user: User, kind: str, terms: dict, **scores: object) -> list[str]:
    """The add-on's version of the two searches behind Immich's own search page."""
    reply = user.call("POST", f"/rater/search/{kind}", json={"terms": terms, **scores})
    return [item["originalFileName"] for item in reply["assets"]["items"]]


def test_search_page_without_text(admin: User, photos: dict) -> None:
    low = {"metric": AESTHETIC["key"], "lte": 6}
    assert search_page(admin, "metadata", {}, scores=[low]) == ["c.jpg", "a.jpg"]
    assert search_page(admin, "metadata", {"order": "asc"}, scores=[low]) == ["a.jpg", "c.jpg"]
    quiet = [BY_AESTHETIC, {"metric": NOISE["key"], "direction": "asc"}]
    assert search_page(admin, "metadata", {"withExif": True}, orderBy=quiet) == [
        "b.jpg",
        "a.jpg",
        "c.jpg",
    ]
    terms = {"takenAfter": "2021-01-01T00:00:00.000Z"}
    assert search_page(admin, "metadata", terms, orderBy=[BY_AESTHETIC]) == ["b.jpg", "c.jpg"]
    assert search_page(admin, "metadata", {"originalFileName": "A.jp"}, scores=[low]) == ["a.jpg"]


def test_search_page_with_text(admin: User, photos: dict) -> None:
    for _ in range(60):
        reply = admin.call("POST", "/search/smart", json={"query": "red"})
        if len(reply["assets"]["items"]) == 4:
            break
        time.sleep(1)
    else:
        raise AssertionError("Immich did not encode the photos")
    low = {"metric": AESTHETIC["key"], "lte": 6}
    assert search_page(admin, "smart", {"query": "red"})[:2] == ["a.jpg", "d.jpg"]
    assert search_page(admin, "smart", {"query": "red"}, scores=[low]) == ["a.jpg", "c.jpg"]
    assert search_page(admin, "smart", {"query": "blue"}, scores=[low]) == ["c.jpg", "a.jpg"]
    by_score = search_page(admin, "smart", {"query": "red"}, orderBy=[BY_AESTHETIC])
    assert by_score[0] == "b.jpg" and sorted(by_score) == ["a.jpg", "b.jpg", "c.jpg"]
    similar = {"queryAssetId": photos["c"][0], "withExif": True}
    assert search_page(admin, "smart", similar, scores=[low]) == ["c.jpg", "a.jpg"]


@pytest.mark.parametrize(("kind", "terms"), [("metadata", {}), ("smart", {"query": "red"})])
def test_search_page_paging(admin: User, photos: dict, kind: str, terms: dict) -> None:
    seen = []
    for page in ("1", "2"):
        body = {"terms": {**terms, "size": 2, "page": int(page)}, "orderBy": [BY_AESTHETIC]}
        assets = admin.call("POST", f"/rater/search/{kind}", json=body)["assets"]
        seen += [item["originalFileName"] for item in assets["items"]]
        assert assets["nextPage"] == ("2" if page == "1" else None)
    assert seen[0] == "b.jpg" and sorted(seen) == ["a.jpg", "b.jpg", "c.jpg"]


def test_search_page_rejects_what_it_would_ignore(admin: User, photos: dict) -> None:
    body = {"terms": {"filter": {}}, "scores": []}
    admin.call("POST", "/rater/search/metadata", status=400, json=body)
    admin.call("POST", "/rater/search/smart", status=400, json=body)
    locked = {"terms": {"visibility": "locked"}}
    admin.call("POST", "/rater/search/metadata", status=401, json=locked)


def test_sending_again_updates_and_keeps(admin: User, photos: dict) -> None:
    sha1 = photos["a"][1]
    admin.send({sha1: (9, None)})
    values = [s["value"] for s in admin.call("GET", f"/rater/assets/{photos['a'][0]}")["scores"]]
    assert values == [9, 10]
    admin.send({sha1: (5.5, None)})


def test_bad_input(admin: User, photos: dict) -> None:
    body = {"metrics": [AESTHETIC["key"]], "assets": [{"checksum": "0" * 40, "values": []}]}
    admin.call("PUT", "/rater/scores", status=400, json=body)
    admin.call("GET", f"/rater/assets/{uuid.uuid4()}", status=400)
    locked = {"filter": {"visibility": {"eq": "locked"}}}
    admin.call("POST", "/rater/search", status=401, json=locked)


def test_other_users_see_nothing(admin: User, photos: dict) -> None:
    body = {"email": "other@example.com", "password": "password", "name": "Other"}
    admin.call("POST", "/admin/users", json={**body, "shouldChangePassword": False})
    other = User(body["email"])
    assert other.search(orderBy=[BY_AESTHETIC])["total"] == 0
    assert search_page(other, "metadata", {}, orderBy=[BY_AESTHETIC]) == []
    assert search_page(other, "smart", {"query": "red"}) == []
    assert other.send({photos["a"][1]: (1, 1)}) == 0
    other.call("GET", f"/rater/assets/{photos['a'][0]}", status=400)


def test_api_key_permissions(admin: User, photos: dict) -> None:
    assert httpx.get(f"{SERVER}/api/rater/metrics").status_code == 401
    created = admin.call("POST", "/api-keys", json={"name": "read", "permissions": ["asset.read"]})
    headers = {"x-api-key": created["secret"]}
    assert httpx.get(f"{SERVER}/api/rater/metrics", headers=headers).is_success
    reply = httpx.put(f"{SERVER}/api/rater/metrics", headers=headers, json={"metrics": []})
    assert reply.status_code == 403


def test_deleting_a_photo_deletes_its_scores(admin: User, photos: dict) -> None:
    asset_id, sha1 = admin.upload("temporary.jpg", "black", "2019:01:01 12:00:00")
    assert admin.send({sha1: (10, 1)}) == 1
    top = {"metric": AESTHETIC["key"], "gte": 10}
    assert admin.names(scores=[top]) == ["temporary.jpg"]
    admin.call("DELETE", "/assets", json={"ids": [asset_id], "force": True})
    assert admin.names(scores=[top]) == []


def test_ratings_page_is_served() -> None:
    reply = httpx.get(f"{SERVER}/ratings")
    assert reply.is_success
    assert "<html" in reply.text

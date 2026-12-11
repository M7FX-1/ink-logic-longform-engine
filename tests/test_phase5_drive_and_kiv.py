"""Phase 5 tests: GoogleDriveStorageBackend, ERR_ASSET_FETCH retries, KIV persistence, and 3A PNG plates."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from engine.characters.expressions import resolve_look
from engine.characters.rigs import LayeredAnchor3ARig
from engine.effects.governor import VarietyHistory
from engine.render.backend import create_canvas
from engine.storage import (
    AssetFetchError,
    GoogleDriveStorageBackend,
    LocalStorageBackend,
    build_storage_backend,
)


class _FakeReq:
    def __init__(self, fn):
        self._fn = fn
        self._done = False

    def execute(self):
        return self._fn()

    def next_chunk(self):
        if not self._done:
            self._done = True
            return None, self._fn()
        return None, self._fn()


class _FakeFilesResource:
    def __init__(self) -> None:
        self.items: dict[str, dict[str, Any]] = {
            "root_pilot": {
                "id": "root_pilot",
                "name": "R4 Long-Form Pilot",
                "mimeType": "application/vnd.google-apps.folder",
                "parents": [],
                "data": b"",
            }
        }
        self._seq = 0
        self.fail_next_n = 0

    def _next_id(self) -> str:
        self._seq += 1
        return f"drv_{self._seq}"

    def _maybe_fail(self) -> None:
        if self.fail_next_n > 0:
            self.fail_next_n -= 1
            raise ConnectionError("Simulated transient Drive 503 error")

    def list(self, q: str = "", **_kwargs):
        def _run():
            self._maybe_fail()
            # Parse simple conditions: name = 'X', 'P' in parents, mimeType = '...'
            matched = []
            for item in self.items.values():
                if f"'{item['id']}'" in q:
                    continue
                ok = True
                if "mimeType = 'application/vnd.google-apps.folder'" in q:
                    if item.get("mimeType") != "application/vnd.google-apps.folder":
                        ok = False
                # Check parent
                for p in item.get("parents", []):
                    if f"'{p}' in parents" in q:
                        break
                else:
                    if " in parents" in q:
                        ok = False
                # Check name if specified
                if "name = '" in q:
                    want_name = q.split("name = '", 1)[1].split("'", 1)[0]
                    if item["name"] != want_name:
                        ok = False
                if ok:
                    matched.append(
                        {
                            "id": item["id"],
                            "name": item["name"],
                            "webViewLink": f"https://drive.google.com/file/d/{item['id']}/view",
                            "size": str(len(item.get("data", b""))),
                        }
                    )
            return {"files": matched}

        return _FakeReq(_run)

    def create(self, body: dict[str, Any], media_body: Any = None, **_kwargs):
        def _run():
            self._maybe_fail()
            fid = self._next_id()
            data = b""
            if media_body is not None:
                data = Path(media_body._filename).read_bytes()
            self.items[fid] = {
                "id": fid,
                "name": body["name"],
                "mimeType": body.get("mimeType", "application/octet-stream"),
                "parents": list(body.get("parents", [])),
                "data": data,
            }
            return {
                "id": fid,
                "name": body["name"],
                "webViewLink": f"https://drive.google.com/file/d/{fid}/view",
            }

        return _FakeReq(_run)

    def update(self, fileId: str, media_body: Any = None, **_kwargs):
        def _run():
            self._maybe_fail()
            item = self.items[fileId]
            if media_body is not None:
                item["data"] = Path(media_body._filename).read_bytes()
            return {
                "id": fileId,
                "name": item["name"],
                "webViewLink": f"https://drive.google.com/file/d/{fileId}/view",
            }

        return _FakeReq(_run)

    def get_media(self, fileId: str, **_kwargs):
        self._maybe_fail()
        data = self.items[fileId]["data"]

        class _FakeMediaReq:
            def __init__(self, payload: bytes):
                self.payload = payload
                self.uri = f"https://drive.test/{fileId}"

        return _FakeMediaReq(data)

    def delete(self, fileId: str, **_kwargs):
        def _run():
            self._maybe_fail()
            self.items.pop(fileId, None)
            return {}

        return _FakeReq(_run)


class _FakeDriveService:
    def __init__(self) -> None:
        self._files = _FakeFilesResource()

    def files(self):
        return self._files


class _FakeDownloader:
    def __init__(self, fh: io.FileIO, request: Any, chunksize: int = 1024):
        self._fh = fh
        self._request = request

    def next_chunk(self):
        self._fh.write(self._request.payload)
        return None, True


def test_google_drive_storage_upload_download_cleanup(tmp_path: Path) -> None:
    svc = _FakeDriveService()
    backend = GoogleDriveStorageBackend(
        folder_id="root_pilot",
        service=svc,
        max_retries=3,
        base_delay_s=0.0,
    )

    chunk_file = tmp_path / "chunk_0000_abcd.mp4"
    chunk_file.write_bytes(b"FAKE_MP4_BYTES_123456")

    key = "chunks/r4-test/chunk_0000_abcd.mp4"
    assert not backend.exists(key)

    with patch("googleapiclient.http.MediaIoBaseDownload", _FakeDownloader):
        fid = backend.upload(chunk_file, key)
        assert fid.startswith("drv_")
        assert backend.exists(key)
        assert backend.get_web_view_link(key) == f"https://drive.google.com/file/d/{fid}/view"

        dl_path = tmp_path / "downloaded.mp4"
        backend.download(key, dl_path)
        assert dl_path.read_bytes() == b"FAKE_MP4_BYTES_123456"

        # Cleanup removes staged chunks for job_id
        deleted_count = backend.cleanup_temp_chunks("r4-test")
        assert deleted_count == 1
        assert not backend.exists(key)


def test_google_drive_storage_retry_and_err_asset_fetch(tmp_path: Path) -> None:
    svc = _FakeDriveService()
    backend = GoogleDriveStorageBackend(
        folder_id="root_pilot",
        service=svc,
        max_retries=3,
        base_delay_s=0.0,
    )
    sample = tmp_path / "sample.txt"
    sample.write_text("hello", encoding="utf-8")

    # Transient failure twice -> succeeds on 3rd attempt
    svc._files.fail_next_n = 2
    fid = backend.upload(sample, "jobs/r4-retry/sample.txt")
    assert fid.startswith("drv_")

    # Persistent failure (>=3 attempts) -> raises AssetFetchError (ERR_ASSET_FETCH)
    svc._files.fail_next_n = 5
    with pytest.raises(AssetFetchError) as exc_info:
        backend.exists("jobs/r4-retry/sample.txt")
    assert exc_info.value.error_code == "ERR_ASSET_FETCH"


def test_build_storage_backend_routing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GDRIVE_CREDENTIALS_JSON", raising=False)
    local = build_storage_backend(storage_dir=tmp_path / "local")
    assert isinstance(local, LocalStorageBackend)

    drive = build_storage_backend(
        drive_folder_id="root_pilot",
        credentials_json=json.dumps({"type": "authorized_user", "client_id": "x", "client_secret": "y", "refresh_token": "z"}),
    )
    assert isinstance(drive, GoogleDriveStorageBackend)


def test_kiv_variety_history_storage_roundtrip(tmp_path: Path) -> None:
    svc = _FakeDriveService()
    backend = GoogleDriveStorageBackend(folder_id="root_pilot", service=svc, base_delay_s=0.0)

    empty = VarietyHistory.load_from_storage(backend, tmp_path / "w1")
    assert empty.recent_effect_ids == []

    hist = VarietyHistory(
        recent_hooks=["paradox_v1"],
        recent_effect_ids=["fx_cam_ken_burns_drift", "fx_ink_draw_svg"],
        recent_categories=["camera", "reveal"],
        last_signature_s=42.5,
    )
    hist.save_to_storage(backend, tmp_path / "w1")

    with patch("googleapiclient.http.MediaIoBaseDownload", _FakeDownloader):
        loaded = VarietyHistory.load_from_storage(backend, tmp_path / "w2")
    assert loaded.recent_hooks == ["paradox_v1"]
    assert loaded.recent_effect_ids == ["fx_cam_ken_burns_drift", "fx_ink_draw_svg"]
    assert loaded.last_signature_s == 42.5


def test_layered_anchor_3a_rig_loads_png_plates(tmp_path: Path) -> None:
    plate_dir = tmp_path / "3a_plates"
    plate_dir.mkdir(parents=True, exist_ok=True)

    body = np.zeros((240, 200, 4), dtype=np.uint8)
    body[60:220, 40:160] = [74, 107, 130, 255]
    head = np.zeros((160, 160, 4), dtype=np.uint8)
    head[20:140, 25:135] = [244, 224, 202, 255]

    cv2.imwrite(str(plate_dir / "3A_blank_plate.png"), cv2.cvtColor(body, cv2.COLOR_RGBA2BGRA))
    cv2.imwrite(str(plate_dir / "3A_head_plate.png"), cv2.cvtColor(head, cv2.COLOR_RGBA2BGRA))
    (plate_dir / "3a_rig_config.json").write_text(
        json.dumps(
            {
                "neck_pivot": [0.5, 0.25],
                "head_pivot": [0.5, 0.85],
                "face_anchor_box": [0.5, 0.52, 0.55, 0.55],
            }
        ),
        encoding="utf-8",
    )

    rig = LayeredAnchor3ARig.from_directory(plate_dir)
    canvas = create_canvas(640, 480, backend="auto")
    params = resolve_look("eureka", intensity=0.85)
    bbox = rig.render(canvas, (0.5, 0.55), 1.0, params, t_s=0.5, viseme="D", acting_mode="lip_sync")
    assert bbox[2] > 0 and bbox[3] > 0

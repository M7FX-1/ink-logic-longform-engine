"""Abstract storage backend for chunk and asset staging (Drive default, R2-ready)."""

from __future__ import annotations

import io
import json
import mimetypes
import os
import shutil
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, TypeVar

T = TypeVar("T")

DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive"]
FOLDER_MIME = "application/vnd.google-apps.folder"
DEFAULT_DRIVE_FOLDER_ID = "1oAmzebAFnokyPJGFq5aAkrT_oPkjwMOa"


class AssetFetchError(RuntimeError):
    """Raised when Drive/R2 asset fetch or upload fails after retries (ERR_ASSET_FETCH)."""

    error_code = "ERR_ASSET_FETCH"


class StorageBackend(ABC):
    """Interface for staging intermediate chunks and final episode outputs."""

    @abstractmethod
    def exists(self, remote_key: str) -> bool:
        """Return True if remote_key already exists in storage."""

    @abstractmethod
    def upload(self, local_path: Path, remote_key: str) -> str:
        """Upload local_path to remote_key and return its URI/identifier."""

    @abstractmethod
    def download(self, remote_key: str, local_path: Path) -> Path:
        """Download remote_key to local_path and return local_path."""

    @abstractmethod
    def delete(self, remote_key: str) -> None:
        """Delete an ephemeral object (e.g., staged chunk after stitch)."""

    def cleanup_temp_chunks(self, job_id: str) -> int:
        """Delete all staged chunks for job_id after successful stitching."""
        return 0


class LocalStorageBackend(StorageBackend):
    """Local filesystem storage backend for unit tests and local dry runs."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir.resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _resolve(self, remote_key: str) -> Path:
        clean_key = remote_key.lstrip("/")
        target = (self.root_dir / clean_key).resolve()
        if not str(target).startswith(str(self.root_dir)):
            raise ValueError(f"Path traversal rejected for key: {remote_key}")
        return target

    def exists(self, remote_key: str) -> bool:
        return self._resolve(remote_key).is_file()

    def upload(self, local_path: Path, remote_key: str) -> str:
        dest = self._resolve(remote_key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_path, dest)
        return f"local://{remote_key}"

    def download(self, remote_key: str, local_path: Path) -> Path:
        src = self._resolve(remote_key)
        if not src.is_file():
            raise FileNotFoundError(f"Missing staged object: {remote_key}")
        local_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, local_path)
        return local_path

    def delete(self, remote_key: str) -> None:
        target = self._resolve(remote_key)
        if target.is_file():
            target.unlink()

    def cleanup_temp_chunks(self, job_id: str) -> int:
        deleted = 0
        for prefix in ("chunks", "temp_chunks"):
            folder = self._resolve(f"{prefix}/{job_id}")
            if folder.is_dir():
                for child in list(folder.iterdir()):
                    if child.is_file():
                        child.unlink()
                        deleted += 1
                try:
                    folder.rmdir()
                except OSError:
                    pass
        return deleted


def _load_drive_credentials(credentials_json: str | dict[str, Any] | None) -> Any:
    raw = credentials_json or os.environ.get("GDRIVE_CREDENTIALS_JSON")
    if not raw:
        raise AssetFetchError("ERR_ASSET_FETCH: Missing GDRIVE_CREDENTIALS_JSON")

    if isinstance(raw, dict):
        info = raw
    else:
        raw_str = str(raw).strip()
        if not raw_str.startswith("{"):
            p = Path(raw_str)
            if p.is_file():
                raw_str = p.read_text(encoding="utf-8")
        try:
            info = json.loads(raw_str)
        except json.JSONDecodeError as exc:
            raise AssetFetchError(f"ERR_ASSET_FETCH: Invalid GDRIVE_CREDENTIALS_JSON: {exc}") from exc

    cred_type = info.get("type", "")
    if cred_type == "service_account":
        from google.oauth2.service_account import Credentials as ServiceAccountCredentials

        return ServiceAccountCredentials.from_service_account_info(info, scopes=DRIVE_SCOPES)
    if cred_type == "authorized_user" or ("refresh_token" in info and "client_id" in info):
        from google.oauth2.credentials import Credentials as UserCredentials

        return UserCredentials.from_authorized_user_info(info, scopes=DRIVE_SCOPES)

    raise AssetFetchError(
        f"ERR_ASSET_FETCH: Unsupported Google Drive credential type '{cred_type or 'unknown'}'"
    )


def _escape_q(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


class GoogleDriveStorageBackend(StorageBackend):
    """Google Drive API v3 storage backend with resumable upload/download & retry."""

    def __init__(
        self,
        folder_id: str = DEFAULT_DRIVE_FOLDER_ID,
        credentials_json: str | dict[str, Any] | None = None,
        service: Any | None = None,
        max_retries: int = 3,
        base_delay_s: float = 0.5,
        chunk_size_bytes: int = 8 * 1024 * 1024,
    ) -> None:
        self.folder_id = folder_id
        self._credentials_json = credentials_json
        self._service = service
        self.max_retries = max(1, int(max_retries))
        self.base_delay_s = max(0.0, float(base_delay_s))
        self.chunk_size_bytes = int(chunk_size_bytes)
        self._folder_cache: dict[tuple[str, str], str] = {}
        self._uploaded_meta: dict[str, dict[str, str]] = {}

    @property
    def service(self) -> Any:
        if self._service is None:
            from googleapiclient.discovery import build

            creds = _load_drive_credentials(self._credentials_json)
            self._service = build("drive", "v3", credentials=creds, cache_discovery=False)
        return self._service

    def _with_retry(self, fn: Callable[[], T], op_name: str) -> T:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return fn()
            except AssetFetchError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < self.max_retries and self.base_delay_s > 0.0:
                    time.sleep(self.base_delay_s * (2 ** attempt))
        raise AssetFetchError(
            f"ERR_ASSET_FETCH: {op_name} failed after {self.max_retries} attempts: {last_exc}"
        ) from last_exc

    def _find_folder(self, parent_id: str, name: str) -> str | None:
        key = (parent_id, name)
        if key in self._folder_cache:
            return self._folder_cache[key]
        q = (
            f"name = '{_escape_q(name)}' and '{_escape_q(parent_id)}' in parents "
            f"and mimeType = '{FOLDER_MIME}' and trashed = false"
        )
        res = self._with_retry(
            lambda: self.service.files()
            .list(q=q, fields="files(id, name)", pageSize=5, supportsAllDrives=True, includeItemsFromAllDrives=True)
            .execute(),
            f"list_folder({name})",
        )
        files = res.get("files", [])
        if files:
            fid = str(files[0]["id"])
            self._folder_cache[key] = fid
            return fid
        return None

    def _ensure_folder(self, parent_id: str, name: str) -> str:
        existing = self._find_folder(parent_id, name)
        if existing:
            return existing
        meta = {"name": name, "mimeType": FOLDER_MIME, "parents": [parent_id]}
        created = self._with_retry(
            lambda: self.service.files()
            .create(body=meta, fields="id", supportsAllDrives=True)
            .execute(),
            f"create_folder({name})",
        )
        fid = str(created["id"])
        self._folder_cache[(parent_id, name)] = fid
        return fid

    def _resolve_parent(self, remote_key: str, create_folders: bool) -> tuple[str | None, str]:
        parts = [p for p in remote_key.strip("/").split("/") if p]
        if not parts:
            raise ValueError(f"Invalid empty remote_key: {remote_key!r}")
        *dirs, filename = parts
        parent_id = self.folder_id
        for d in dirs:
            if create_folders:
                parent_id = self._ensure_folder(parent_id, d)
            else:
                found = self._find_folder(parent_id, d)
                if not found:
                    return None, filename
                parent_id = found
        return parent_id, filename

    def _find_file(self, parent_id: str, filename: str) -> dict[str, Any] | None:
        q = (
            f"name = '{_escape_q(filename)}' and '{_escape_q(parent_id)}' in parents "
            "and trashed = false"
        )
        res = self._with_retry(
            lambda: self.service.files()
            .list(
                q=q,
                fields="files(id, name, webViewLink, size)",
                pageSize=5,
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            .execute(),
            f"find_file({filename})",
        )
        files = res.get("files", [])
        return files[0] if files else None

    def exists(self, remote_key: str) -> bool:
        parent_id, filename = self._resolve_parent(remote_key, create_folders=False)
        if parent_id is None:
            return False
        return self._find_file(parent_id, filename) is not None

    def upload(self, local_path: Path, remote_key: str) -> str:
        from googleapiclient.http import MediaFileUpload

        local_path = Path(local_path)
        if not local_path.is_file():
            raise FileNotFoundError(f"Cannot upload missing file: {local_path}")

        parent_id, filename = self._resolve_parent(remote_key, create_folders=True)
        assert parent_id is not None

        mime_type, _ = mimetypes.guess_type(str(local_path))
        mime_type = mime_type or "application/octet-stream"

        def _do_upload() -> dict[str, Any]:
            media = MediaFileUpload(
                str(local_path),
                mimetype=mime_type,
                resumable=True,
                chunksize=self.chunk_size_bytes,
            )
            existing = self._find_file(parent_id, filename)
            if existing:
                req = self.service.files().update(
                    fileId=existing["id"],
                    media_body=media,
                    fields="id, name, webViewLink",
                    supportsAllDrives=True,
                )
            else:
                req = self.service.files().create(
                    body={"name": filename, "parents": [parent_id]},
                    media_body=media,
                    fields="id, name, webViewLink",
                    supportsAllDrives=True,
                )
            response = None
            while response is None:
                _status, response = req.next_chunk()
            return response

        uploaded = self._with_retry(_do_upload, f"upload({remote_key})")
        file_id = str(uploaded["id"])
        web_link = str(uploaded.get("webViewLink") or f"https://drive.google.com/file/d/{file_id}/view")
        self._uploaded_meta[remote_key] = {"id": file_id, "webViewLink": web_link}
        return file_id

    def download_by_id(self, file_id: str, local_path: Path) -> Path:
        from googleapiclient.http import MediaIoBaseDownload

        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)

        def _do_download() -> None:
            request = self.service.files().get_media(fileId=file_id, supportsAllDrives=True)
            with io.FileIO(str(local_path), "wb") as fh:
                downloader = MediaIoBaseDownload(fh, request, chunksize=self.chunk_size_bytes)
                done = False
                while not done:
                    _status, done = downloader.next_chunk()

        self._with_retry(_do_download, f"download_by_id({file_id})")
        return local_path

    def download(self, remote_key: str, local_path: Path) -> Path:
        parent_id, filename = self._resolve_parent(remote_key, create_folders=False)
        if parent_id is None:
            raise AssetFetchError(f"ERR_ASSET_FETCH: Missing folder for {remote_key}")
        found = self._find_file(parent_id, filename)
        if not found:
            raise AssetFetchError(f"ERR_ASSET_FETCH: Missing file {remote_key}")
        return self.download_by_id(str(found["id"]), local_path)

    def delete(self, remote_key: str) -> None:
        parent_id, filename = self._resolve_parent(remote_key, create_folders=False)
        if parent_id is None:
            return
        found = self._find_file(parent_id, filename)
        if not found:
            return
        self._with_retry(
            lambda: self.service.files().delete(fileId=found["id"], supportsAllDrives=True).execute(),
            f"delete({remote_key})",
        )

    def cleanup_temp_chunks(self, job_id: str) -> int:
        deleted = 0
        for prefix in ("chunks", "temp_chunks"):
            prefix_id = self._find_folder(self.folder_id, prefix)
            if not prefix_id:
                continue
            job_folder_id = self._find_folder(prefix_id, job_id)
            if not job_folder_id:
                continue
            q = f"'{_escape_q(job_folder_id)}' in parents and trashed = false"
            res = self._with_retry(
                lambda q=q: self.service.files()
                .list(q=q, fields="files(id, name)", pageSize=200, supportsAllDrives=True, includeItemsFromAllDrives=True)
                .execute(),
                f"list_chunks({prefix}/{job_id})",
            )
            for f in res.get("files", []):
                fid = str(f["id"])
                self._with_retry(
                    lambda fid=fid: self.service.files().delete(fileId=fid, supportsAllDrives=True).execute(),
                    f"delete_chunk({fid})",
                )
                deleted += 1
            self._with_retry(
                lambda jid=job_folder_id: self.service.files().delete(fileId=jid, supportsAllDrives=True).execute(),
                f"delete_chunk_folder({prefix}/{job_id})",
            )
        return deleted

    def get_file_id(self, remote_key: str) -> str | None:
        if remote_key in self._uploaded_meta:
            return self._uploaded_meta[remote_key]["id"]
        parent_id, filename = self._resolve_parent(remote_key, create_folders=False)
        if parent_id is None:
            return None
        found = self._find_file(parent_id, filename)
        return str(found["id"]) if found else None

    def get_web_view_link(self, remote_key: str) -> str | None:
        if remote_key in self._uploaded_meta:
            return self._uploaded_meta[remote_key]["webViewLink"]
        fid = self.get_file_id(remote_key)
        return f"https://drive.google.com/file/d/{fid}/view" if fid else None


def build_storage_backend(
    storage_dir: Path | None = None,
    drive_folder_id: str | None = None,
    credentials_json: str | None = None,
) -> StorageBackend:
    """Select GoogleDriveStorageBackend when Drive credentials are provided, else LocalStorageBackend."""
    creds = credentials_json or os.environ.get("GDRIVE_CREDENTIALS_JSON")
    if drive_folder_id and creds:
        return GoogleDriveStorageBackend(folder_id=drive_folder_id, credentials_json=creds)
    if storage_dir is not None:
        return LocalStorageBackend(storage_dir)
    if creds:
        return GoogleDriveStorageBackend(
            folder_id=drive_folder_id or DEFAULT_DRIVE_FOLDER_ID,
            credentials_json=creds,
        )
    raise ValueError("Either storage_dir or (drive_folder_id + GDRIVE_CREDENTIALS_JSON) is required")

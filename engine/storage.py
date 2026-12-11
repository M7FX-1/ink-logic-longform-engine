"""Abstract storage backend for chunk and asset staging (Drive default, R2-ready)."""

from __future__ import annotations

import shutil
from abc import ABC, abstractmethod
from pathlib import Path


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


class GoogleDriveStorageBackend(StorageBackend):
    """Google Drive staging backend (wired with Drive API credentials in Phase 4)."""

    def __init__(self, folder_id: str) -> None:
        self.folder_id = folder_id

    def exists(self, remote_key: str) -> bool:
        raise NotImplementedError("GoogleDriveStorageBackend.exists is wired in Phase 4")

    def upload(self, local_path: Path, remote_key: str) -> str:
        raise NotImplementedError("GoogleDriveStorageBackend.upload is wired in Phase 4")

    def download(self, remote_key: str, local_path: Path) -> Path:
        raise NotImplementedError("GoogleDriveStorageBackend.download is wired in Phase 4")

    def delete(self, remote_key: str) -> None:
        raise NotImplementedError("GoogleDriveStorageBackend.delete is wired in Phase 4")

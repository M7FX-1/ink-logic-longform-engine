#!/usr/bin/env python3
"""Upload an R4 longform video to YouTube as unlisted with resumable chunks and webhook callback.

Used by .github/workflows/r4-youtube-unlisted-upload.yml after QA Gate 9 and
editorial_lint pass. Supports downloading MP4/thumbnail/SRT from Google Drive,
resumable 16 MiB chunk upload with exponential backoff, thumbnail upload,
captions upload, and N8N callback POST.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import requests
from google.oauth2.credentials import Credentials
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload

CHUNK_SIZE_BYTES = 16 * 1024 * 1024  # 16 MiB
MAX_RETRIES = 6
RETRIABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def download_drive_file(drive_service, file_id: str, dest_path: Path) -> Path:
    """Download a file from Google Drive by file_id to dest_path."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    request = drive_service.files().get_media(fileId=file_id)
    with io.FileIO(str(dest_path), "wb") as fh:
        downloader = MediaIoBaseDownload(fh, request, chunksize=CHUNK_SIZE_BYTES)
        done = False
        while not done:
            _, done = downloader.next_chunk()
    return dest_path


def upload_video_resumable(
    youtube_service,
    video_path: Path,
    title: str,
    description: str,
    category_id: str = "27",  # Education
    tags: Optional[list] = None,
) -> str:
    """Upload MP4 as privacyStatus='unlisted' using 16 MiB resumable chunks + backoff."""
    body = {
        "snippet": {
            "title": title,
            "description": description,
            "categoryId": category_id,
            "tags": tags or [],
        },
        "status": {
            "privacyStatus": "unlisted",
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(
        str(video_path),
        mimetype="video/mp4",
        chunksize=CHUNK_SIZE_BYTES,
        resumable=True,
    )
    request = youtube_service.videos().insert(
        part="snippet,status",
        body=body,
        media_body=media,
    )

    response = None
    retries = 0
    while response is None:
        try:
            status, response = request.next_chunk()
            if status:
                pct = int(status.progress() * 100)
                print(f"[upload] progress: {pct}%", flush=True)
            retries = 0
        except HttpError as exc:
            if exc.resp.status in RETRIABLE_STATUS_CODES and retries < MAX_RETRIES:
                retries += 1
                sleep_s = (2 ** retries) + random.uniform(0, 1)
                print(
                    f"[upload] HTTP {exc.resp.status}, retrying in {sleep_s:.1f}s "
                    f"(attempt {retries}/{MAX_RETRIES})",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(sleep_s)
            else:
                raise
        except (OSError, ConnectionError, TimeoutError) as exc:
            if retries < MAX_RETRIES:
                retries += 1
                sleep_s = (2 ** retries) + random.uniform(0, 1)
                print(
                    f"[upload] transient error {exc!r}, retrying in {sleep_s:.1f}s "
                    f"(attempt {retries}/{MAX_RETRIES})",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(sleep_s)
            else:
                raise

    video_id = response["id"]
    print(f"[upload] complete: video_id={video_id}", flush=True)
    return video_id


def set_thumbnail(youtube_service, video_id: str, thumbnail_path: Path) -> bool:
    """Attach custom thumbnail via thumbnails.set."""
    media = MediaFileUpload(str(thumbnail_path), mimetype="image/png", resumable=False)
    youtube_service.thumbnails().set(videoId=video_id, media_body=media).execute()
    print(f"[thumbnail] uploaded for video_id={video_id}", flush=True)
    return True


def insert_captions(
    youtube_service,
    video_id: str,
    srt_path: Path,
    language: str = "en",
    name: str = "English",
) -> bool:
    """Attach SRT captions via captions.insert."""
    body = {
        "snippet": {
            "videoId": video_id,
            "language": language,
            "name": name,
            "isDraft": False,
        }
    }
    media = MediaFileUpload(str(srt_path), mimetype="application/x-subrip", resumable=False)
    youtube_service.captions().insert(
        part="snippet",
        body=body,
        media_body=media,
    ).execute()
    print(f"[captions] uploaded for video_id={video_id}", flush=True)
    return True


def post_n8n_callback(webhook_url: str, payload: Dict[str, object]) -> None:
    """POST callback JSON to N8N_CALLBACK_WEBHOOK_URL."""
    resp = requests.post(webhook_url, json=payload, timeout=30)
    resp.raise_for_status()
    print(f"[callback] POST {webhook_url} -> HTTP {resp.status_code}", flush=True)


def build_drive_service(creds_path: str):
    creds = service_account.Credentials.from_service_account_file(
        creds_path,
        scopes=["https://www.googleapis.com/auth/drive.readonly"],
    )
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def build_youtube_service(token_path: str):
    creds = Credentials.from_authorized_user_file(
        token_path,
        scopes=[
            "https://www.googleapis.com/auth/youtube.upload",
            "https://www.googleapis.com/auth/youtube.force-ssl",
        ],
    )
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def resolve_gha_run_url() -> str:
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    run_id = os.environ.get("GITHUB_RUN_ID", "")
    if repo and run_id:
        return f"{server}/{repo}/actions/runs/{run_id}"
    return ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download from Drive & upload unlisted to YouTube.")
    parser.add_argument("--episode-id", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--description-file", type=Path, required=True)
    parser.add_argument("--video-path", type=Path, default=None)
    parser.add_argument("--thumbnail-path", type=Path, default=None)
    parser.add_argument("--srt-path", type=Path, default=None)
    parser.add_argument("--drive-file-id", default=None)
    parser.add_argument("--thumbnail-drive-id", default=None)
    parser.add_argument("--srt-drive-id", default=None)
    parser.add_argument("--download-dir", type=Path, default=Path("/tmp/r4_assets"))
    parser.add_argument("--drive-creds", default=os.environ.get("GOOGLE_DRIVE_CREDENTIALS_PATH"))
    parser.add_argument("--youtube-token", default=os.environ.get("YOUTUBE_TOKEN_PATH"))
    parser.add_argument("--webhook-url", default=os.environ.get("N8N_CALLBACK_WEBHOOK_URL"))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    description = args.description_file.read_text(encoding="utf-8") if args.description_file.exists() else ""

    video_path = args.video_path
    thumb_path = args.thumbnail_path
    srt_path = args.srt_path
    gha_run_url = resolve_gha_run_url()

    if args.dry_run:
        payload = {
            "episode_id": args.episode_id,
            "video_id": "DRY_RUN_VIDEO_ID",
            "youtube_video_id": "DRY_RUN_VIDEO_ID",
            "youtube_url": "https://youtu.be/DRY_RUN_VIDEO_ID",
            "drive_file_id": args.drive_file_id or "",
            "unique_asset_key": f"{args.episode_id}:{args.drive_file_id or 'DRY_RUN_VIDEO_ID'}",
            "privacy_status": "unlisted",
            "title": args.title,
            "thumbnail_uploaded": bool(thumb_path or args.thumbnail_drive_id),
            "captions_uploaded": bool(srt_path or args.srt_drive_id),
            "qa_lint_passed": True,
            "gha_run_url": gha_run_url,
            "status": "dry_run",
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        print(json.dumps(payload, indent=2))
        return 0

    if not args.youtube_token:
        raise ValueError("Missing --youtube-token or YOUTUBE_TOKEN_PATH env var.")

    if args.drive_file_id or args.thumbnail_drive_id or args.srt_drive_id:
        if not args.drive_creds:
            raise ValueError("Missing --drive-creds or GOOGLE_DRIVE_CREDENTIALS_PATH env var.")
        drive_svc = build_drive_service(args.drive_creds)
        if args.drive_file_id and not video_path:
            video_path = download_drive_file(
                drive_svc, args.drive_file_id, args.download_dir / f"{args.episode_id}.mp4"
            )
        if args.thumbnail_drive_id and not thumb_path:
            thumb_path = download_drive_file(
                drive_svc, args.thumbnail_drive_id, args.download_dir / f"{args.episode_id}_thumb.png"
            )
        if args.srt_drive_id and not srt_path:
            srt_path = download_drive_file(
                drive_svc, args.srt_drive_id, args.download_dir / f"{args.episode_id}.srt"
            )

    if not video_path or not video_path.exists():
        raise FileNotFoundError(f"Video MP4 not found: {video_path}")

    yt_svc = build_youtube_service(args.youtube_token)
    video_id = upload_video_resumable(yt_svc, video_path, args.title, description)

    thumb_ok = False
    if thumb_path and thumb_path.exists():
        thumb_ok = set_thumbnail(yt_svc, video_id, thumb_path)

    captions_ok = False
    if srt_path and srt_path.exists():
        captions_ok = insert_captions(yt_svc, video_id, srt_path)

    payload = {
        "episode_id": args.episode_id,
        "video_id": video_id,
        "youtube_video_id": video_id,
        "youtube_url": f"https://youtu.be/{video_id}",
        "drive_file_id": args.drive_file_id or "",
        "unique_asset_key": f"{args.episode_id}:{args.drive_file_id or video_id}",
        "privacy_status": "unlisted",
        "title": args.title,
        "thumbnail_uploaded": thumb_ok,
        "captions_uploaded": captions_ok,
        "qa_lint_passed": True,
        "gha_run_url": gha_run_url,
        "status": "uploaded_unlisted",
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    print(json.dumps(payload, indent=2))

    if args.webhook_url:
        post_n8n_callback(args.webhook_url, payload)
    else:
        print("[callback] N8N_CALLBACK_WEBHOOK_URL not set; skipping webhook POST.", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Phase 0 environment bootstrap verification and n8n heartbeat emitter."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any

from engine import __version__


def check_runtime_dependencies() -> dict[str, Any]:
    """Verify skia-python, pycairo, and ffmpeg CLI availability."""
    results: dict[str, Any] = {
        "python_version": platform.python_version(),
        "skia_python": {"available": False, "version": None, "error": None},
        "pycairo": {"available": False, "version": None, "error": None},
        "ffmpeg": {"available": False, "path": None, "version": None, "error": None},
    }

    try:
        import skia  # type: ignore[import-not-found]

        results["skia_python"]["available"] = True
        results["skia_python"]["version"] = getattr(skia, "__version__", "installed")
    except Exception as exc:  # pragma: no cover - depends on environment
        results["skia_python"]["error"] = str(exc)

    try:
        import cairo  # type: ignore[import-not-found]

        results["pycairo"]["available"] = True
        results["pycairo"]["version"] = getattr(cairo, "version", "installed")
    except Exception as exc:  # pragma: no cover - depends on environment
        results["pycairo"]["error"] = str(exc)

    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        try:
            proc = subprocess.run(
                [ffmpeg_path, "-version"],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
            first_line = proc.stdout.splitlines()[0] if proc.stdout else "unknown"
            results["ffmpeg"]["available"] = True
            results["ffmpeg"]["path"] = ffmpeg_path
            results["ffmpeg"]["version"] = first_line
        except Exception as exc:  # pragma: no cover
            results["ffmpeg"]["error"] = str(exc)
    else:
        results["ffmpeg"]["error"] = "ffmpeg binary not found in PATH"

    return results


def build_heartbeat_payload(
    job_id: str,
    checks: dict[str, Any],
    run_url: str | None = None,
) -> dict[str, Any]:
    """Construct a structured Phase 0 heartbeat payload for n8n."""
    all_ok = (
        checks["skia_python"]["available"]
        and checks["pycairo"]["available"]
        and checks["ffmpeg"]["available"]
    )
    return {
        "event": "longform_engine_heartbeat",
        "phase": "phase_0_ci_skeleton",
        "engine_version": __version__,
        "job_id": job_id,
        "status": "READY" if all_ok else "DEGRADED",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_url": run_url,
        "checks": checks,
    }


def post_heartbeat(callback_url: str | None, payload: dict[str, Any]) -> dict[str, Any]:
    """POST heartbeat JSON to n8n callback URL; dry-run safe when URL is unset."""
    if not callback_url or not callback_url.strip():
        return {"dispatched": False, "mode": "dry_run", "reason": "N8N_CALLBACK_URL unset"}

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        callback_url.strip(),
        data=body,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "ink-logic-longform-engine/0.1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return {
                "dispatched": True,
                "mode": "live",
                "http_status": resp.status,
            }
    except urllib.error.URLError as exc:
        return {
            "dispatched": False,
            "mode": "live_error",
            "error": str(exc),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify rendering runtime and emit n8n heartbeat.")
    parser.add_argument("--job-id", default="phase0-ci-heartbeat", help="Job ID for heartbeat.")
    parser.add_argument(
        "--callback-url",
        default=os.environ.get("N8N_CALLBACK_URL", ""),
        help="Optional n8n webhook URL (dry-run if empty).",
    )
    parser.add_argument(
        "--run-url",
        default=os.environ.get("GITHUB_RUN_URL", ""),
        help="Optional GitHub Actions run URL.",
    )
    parser.add_argument(
        "--require-renderers",
        action="store_true",
        help="Exit non-zero if skia-python, pycairo, or ffmpeg is unavailable.",
    )
    args = parser.parse_args(argv)

    checks = check_runtime_dependencies()
    payload = build_heartbeat_payload(
        job_id=args.job_id,
        checks=checks,
        run_url=args.run_url or None,
    )
    dispatch_result = post_heartbeat(args.callback_url, payload)

    output = {
        "heartbeat": payload,
        "callback_result": dispatch_result,
    }
    print(json.dumps(output, indent=2))

    if args.require_renderers and payload["status"] != "READY":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

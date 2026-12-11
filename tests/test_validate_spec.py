"""Unit tests for Phase 0 job_spec schema validation and heartbeat."""

from __future__ import annotations

from pathlib import Path

import pytest

from engine.bootstrap_check import build_heartbeat_payload, post_heartbeat
from engine.validate_spec import (
    SpecValidationError,
    main as validate_cli_main,
    validate_job_spec_file,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SAMPLE_SPEC = FIXTURES_DIR / "sample_job_spec.json"
MALFORMED_SPEC = FIXTURES_DIR / "malformed_job_spec.json"


def test_sample_job_spec_validates() -> None:
    data = validate_job_spec_file(SAMPLE_SPEC)
    assert data["job_id"] == "SAMPLE-001-phase0-fixture"
    assert data["episode_meta"]["fps"] == 30


def test_malformed_job_spec_is_rejected() -> None:
    with pytest.raises(SpecValidationError) as exc_info:
        validate_job_spec_file(MALFORMED_SPEC)
    assert exc_info.value.error_code == "ERR_SPEC_INVALID"
    assert len(exc_info.value.errors) >= 1


def test_cli_exit_codes() -> None:
    assert validate_cli_main([str(SAMPLE_SPEC)]) == 0
    assert validate_cli_main([str(MALFORMED_SPEC)]) == 1


def test_heartbeat_dry_run_safe() -> None:
    checks = {
        "python_version": "3.12.0",
        "skia_python": {"available": True, "version": "144.1", "error": None},
        "pycairo": {"available": True, "version": "1.29.2", "error": None},
        "ffmpeg": {"available": True, "path": "/usr/bin/ffmpeg", "version": "ffmpeg", "error": None},
    }
    payload = build_heartbeat_payload("test-job", checks)
    assert payload["status"] == "READY"
    result = post_heartbeat(None, payload)
    assert result["mode"] == "dry_run"
    assert result["dispatched"] is False

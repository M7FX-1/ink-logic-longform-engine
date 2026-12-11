# Ink & Logic Long-Form Video Engine

Automated, deterministic 16:9 (1920x1080 @ 30fps) video editing and animation engine for the **Ink & Logic** channel.

## Architecture (Phase 0 — Repo & CI Skeleton)

- **Frame Renderer:** `skia-python` (primary) with `pycairo` fallback, piped via `rawvideo` stdin to FFmpeg CLI (`libx264 -preset fast -crf 20`).
- **Audio & Alignment:** `Kokoro-82M` + `misaki` native timing (with `faster-whisper` + `Rhubarb Lip Sync v1.14.0` fallback), mastered to `-14.0 LUFS / -1.0 dBTP`.
- **Cloud CI:** Public GitHub Actions (`ubuntu-24.04`) matrix with private assets fetched at runtime via encrypted Secrets.

## Directory Layout

```text
.
├── .github/workflows/render_longform.yml
├── engine/
│   ├── __init__.py
│   ├── bootstrap_check.py
│   └── validate_spec.py
├── plugins/effects/
├── schemas/
│   └── job_spec.schema.json
├── tests/
│   ├── fixtures/
│   │   ├── malformed_job_spec.json
│   │   └── sample_job_spec.json
│   └── test_validate_spec.py
├── .gitignore
└── requirements.txt
```

## Local Validation

```bash
python3 -m engine.validate_spec tests/fixtures/sample_job_spec.json
pytest -v
```

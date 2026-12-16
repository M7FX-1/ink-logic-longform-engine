"""CLI and library validator for Ink & Logic long-form job_spec.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from engine.policy.r12_physics import validate_r12_and_limited_animation

DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schemas" / "job_spec.schema.json"


class SpecValidationError(Exception):
    """Raised when a job specification fails Draft 2020-12 schema or R-12 validation."""

    def __init__(self, errors: list[dict[str, str]]) -> None:
        self.error_code = "ERR_SPEC_INVALID"
        self.errors = errors
        summary = "; ".join(f"{e['path']}: {e['message']}" for e in errors[:5])
        super().__init__(f"{self.error_code} (400): {summary}")


def load_schema(schema_path: Path = DEFAULT_SCHEMA_PATH) -> dict[str, Any]:
    with schema_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _find_forbidden_uri_schemes(obj: Any, path: str = "") -> list[dict[str, str]]:
    """Recursively reject forbidden URI schemes (e.g., gdrive:// instead of drive://)."""
    found: list[dict[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{path}.{k}" if path else str(k)
            found.extend(_find_forbidden_uri_schemes(v, sub))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            sub = f"{path}[{idx}]"
            found.extend(_find_forbidden_uri_schemes(item, sub))
    elif isinstance(obj, str):
        if obj.strip().lower().startswith("gdrive://"):
            found.append(
                {
                    "path": path or "<root>",
                    "message": f"Forbidden URI scheme 'gdrive://' in '{obj}'; use 'drive://' or 'builtin://'",
                }
            )
    return found



def _validate_animated_gif_rules(spec_data: dict[str, Any]) -> list[dict[str, str]]:
    """Validate hero_animated_gif tier requirements and Gate-4 once_hold freeze safety."""
    errors: list[dict[str, str]] = []
    chapters = spec_data.get("chapters")
    if not isinstance(chapters, list):
        return errors

    for ch_idx, ch in enumerate(chapters):
        if not isinstance(ch, dict):
            continue
        scenes = ch.get("scenes")
        if not isinstance(scenes, list):
            continue
        for sc_idx, sc in enumerate(scenes):
            if not isinstance(sc, dict):
                continue
            sid = str(sc.get("scene_id") or f"scene_{sc_idx}")
            base_path = f"chapters[{ch_idx}].scenes[{sc_idx}]"
            asset_tier = str(sc.get("asset_tier") or "").strip().lower()
            sc_gif = sc.get("animated_gif") if isinstance(sc.get("animated_gif"), dict) else None
            pl_layers = sc.get("parallax_layers") if isinstance(sc.get("parallax_layers"), list) else []
            layer_gifs = [
                (i, ly["animated_gif"])
                for i, ly in enumerate(pl_layers)
                if isinstance(ly, dict) and isinstance(ly.get("animated_gif"), dict)
            ]

            if asset_tier == "hero_animated_gif" and sc_gif is None and not layer_gifs:
                errors.append(
                    {
                        "path": f"{base_path}.animated_gif",
                        "message": (
                            f"Scene '{sid}' has asset_tier='hero_animated_gif' but declares no "
                            "scene-level or parallax_layers[].animated_gif configuration"
                        ),
                    }
                )

            camera_only = bool(sc.get("camera_only", False))
            dur_s = float(sc.get("duration_s") or 0.0)
            all_gifs: list[tuple[str, dict[str, Any]]] = []
            if sc_gif is not None:
                all_gifs.append((f"{base_path}.animated_gif", sc_gif))
            for i, gcfg in layer_gifs:
                all_gifs.append((f"{base_path}.parallax_layers[{i}].animated_gif", gcfg))

            for gpath, gcfg in all_gifs:
                lmode = str(gcfg.get("loop_mode") or "ping_pong").strip().lower()
                if lmode == "once_hold" and camera_only and dur_s > 4.5:
                    errors.append(
                        {
                            "path": f"{gpath}.loop_mode",
                            "message": (
                                f"Scene '{sid}' combines loop_mode='once_hold' with camera_only=true "
                                f"and duration_s={dur_s:.2f}s (> 4.5s), risking Gate-4 freezedetect failure; "
                                "use 'ping_pong'/'loop', shorten duration_s <= 4.5s, or disable camera_only"
                            ),
                        }
                    )
    return errors


def validate_job_spec(
    spec_data: dict[str, Any],
    schema_path: Path = DEFAULT_SCHEMA_PATH,
) -> list[dict[str, str]]:
    """Validate a parsed job spec dict against the Draft 2020-12 JSON Schema and R-12 physics rules.

    Returns an empty list if valid; otherwise raises SpecValidationError.
    """
    schema = load_schema(schema_path)
    validator = Draft202012Validator(schema)
    raw_errors = sorted(validator.iter_errors(spec_data), key=lambda err: list(err.absolute_path))

    formatted: list[dict[str, str]] = []
    for err in raw_errors:
        path = ".".join(str(part) for part in err.absolute_path) or "<root>"
        formatted.append({"path": path, "message": err.message})
    formatted.extend(_find_forbidden_uri_schemes(spec_data))
    formatted.extend(_validate_animated_gif_rules(spec_data))

    r12_report = validate_r12_and_limited_animation(spec_data)
    if not r12_report.passed:
        for violation in r12_report.violations:
            formatted.append({"path": "r12_physics", "message": violation})

    if formatted:
        raise SpecValidationError(formatted)

    return []


def validate_job_spec_file(
    spec_path: Path,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
) -> dict[str, Any]:
    """Load and validate a job spec JSON file."""
    with spec_path.open("r", encoding="utf-8") as fh:
        spec_data = json.load(fh)
    validate_job_spec(spec_data, schema_path=schema_path)
    return spec_data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate an Ink & Logic long-form job_spec.json against Draft 2020-12 schema."
    )
    parser.add_argument("spec_path", type=Path, help="Path to the job_spec JSON file.")
    parser.add_argument(
        "--schema",
        type=Path,
        default=DEFAULT_SCHEMA_PATH,
        help="Optional override path to job_spec.schema.json.",
    )
    args = parser.parse_args(argv)

    try:
        spec_data = validate_job_spec_file(args.spec_path, schema_path=args.schema)
    except (json.JSONDecodeError, OSError) as exc:
        print(
            json.dumps(
                {
                    "status": "INVALID",
                    "error_code": "ERR_SPEC_INVALID",
                    "errors": [{"path": "<file>", "message": str(exc)}],
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 1
    except SpecValidationError as exc:
        print(
            json.dumps(
                {
                    "status": "INVALID",
                    "error_code": exc.error_code,
                    "errors": exc.errors,
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 1

    print(
        json.dumps(
            {
                "status": "VALID",
                "job_id": spec_data.get("job_id"),
                "schema_version": spec_data.get("schema_version"),
                "chapters": len(spec_data.get("chapters", [])),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

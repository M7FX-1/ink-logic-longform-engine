#!/usr/bin/env python3
"""Automated consistency, schema, word-cap, drift, and skill-pin tests for Ink & Logic Constitution v2.2."""
from __future__ import annotations

import copy
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Iterable

from jsonschema import Draft202012Validator

CONSTITUTION_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CONSTITUTION_DIR.parent
CONFIG_PATH = CONSTITUTION_DIR / "constitution_config.json"
RULES_PATH = CONSTITUTION_DIR / "EDITING_ANIMATION_CONSTITUTION.md"
SCHEMAS_DIR = CONSTITUTION_DIR / "schemas"
EXAMPLES_DIR = CONSTITUTION_DIR / "examples"

SCHEMA_EXAMPLE_PAIRS = [
    ("timeline.schema.json", "timeline_full.json"),
    ("render_plan.schema.json", "render_plan_example.json"),
    ("asset_manifest.schema.json", "asset_manifest_example.json"),
    ("music_manifest.schema.json", "music_manifest_example.json"),
    ("published_ledger.schema.json", "published_ledger_example.json"),
    ("qa_report.schema.json", "qa_report_example.json"),
    ("fix_ticket.schema.json", "fix_ticket_example.json"),
]


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    return json.loads(config_path.read_text(encoding="utf-8"))


def validate_all_schemas(
    schemas_dir: Path = SCHEMAS_DIR,
    examples_dir: Path = EXAMPLES_DIR,
) -> list[str]:
    """Validate all 7 runtime examples against their Draft 2020-12 JSON Schemas."""
    errors: list[str] = []
    for schema_name, example_name in SCHEMA_EXAMPLE_PAIRS:
        sp = schemas_dir / schema_name
        ep = examples_dir / example_name
        if not sp.exists():
            errors.append(f"Missing schema: {sp}")
            continue
        if not ep.exists():
            errors.append(f"Missing example: {ep}")
            continue
        try:
            schema = json.loads(sp.read_text(encoding="utf-8"))
            inst = json.loads(ep.read_text(encoding="utf-8"))
            Draft202012Validator.check_schema(schema)
            Draft202012Validator(schema).validate(inst)
        except Exception as exc:
            errors.append(f"Schema validation failed for {example_name} vs {schema_name}: {exc}")
    return errors


def check_rules_against_config(rules_text: str, cfg: dict) -> list[str]:
    """Verify word cap, cleanliness, and zero numeric drift between rules doc and config."""
    errors: list[str] = []

    # 1. Word count & cleanliness
    max_words = int(cfg["constitution_doc"]["max_words"])
    word_count = len(rules_text.split())
    if word_count > max_words:
        errors.append(f"EDITING_ANIMATION_CONSTITUTION.md word count {word_count} > {max_words}")

    if re.search(r"google\.com/search\?q=", rules_text):
        errors.append("Found google.com/search?q= link in EDITING_ANIMATION_CONSTITUTION.md")
    if re.search(r"https?://", rules_text):
        errors.append("Found inline URL (http/https) in EDITING_ANIMATION_CONSTITUTION.md")
    if "[heuristic]" in rules_text:
        errors.append("Found [heuristic] tag in EDITING_ANIMATION_CONSTITUTION.md (belongs in EVIDENCE.md)")
    if "$$" in rules_text:
        errors.append("Found LaTeX display math ($$) in EDITING_ANIMATION_CONSTITUTION.md")

    # 2. Key numeric & string assertions tied directly to constitution_config.json
    ver = cfg["version"]
    sh = cfg["profiles"]["shorts_9x16"]
    lf = cfg["profiles"]["longform_16x9"]
    duck = cfg["audio"]["r02_ducking"]
    rend = cfg["render"]
    ar = cfg["anti_repetition"]
    qa1 = cfg["qa_gates"]["QA-01"]
    qa6 = cfg["qa_gates"]["QA-06"]
    font = cfg["caption_font"]

    expected_tokens = [
        ("version", ver),
        ("shorts_default_fps", f"{rend['shorts_default_fps']} fps"),
        ("shorts_kinetic_optin_fps", f"{rend['shorts_kinetic_optin_fps']} fps"),
        ("shorts_chunks", f"{rend['shorts_chunks'][0]}–{rend['shorts_chunks'][1]}"),
        ("longform_chunks", f"{rend['longform_chunks'][0]}–{rend['longform_chunks'][1]}"),
        ("transform_epsilon_px", f"{rend['transform_epsilon_px']} px"),
        ("zoom_epsilon", f"{rend['zoom_epsilon']}"),
        ("flush_limit_hours", f"{rend['flush_limit_hours']} h"),
        ("shorts_lufs", f"{sh['loudness_target_lufs']:.1f}"),
        ("shorts_tp", f"{sh['true_peak_max_dbtp']:.1f} dBTP"),
        ("longform_lufs", f"{lf['loudness_target_lufs']:.1f}"),
        ("longform_tp", f"{lf['true_peak_max_dbtp']:.1f} dBTP"),
        ("shorts_min_scene_s", f"{sh['min_scene_s']:.1f} s"),
        ("shorts_min_montage_s", f"{sh['min_montage_scene_s']:.1f} s"),
        ("longform_min_scene_s", f"{lf['min_scene_s']:.1f} s"),
        ("shorts_title_safe", str(sh["safe_zones"]["title_safe_rect"])),
        ("shorts_caption_rect", str(sh["safe_zones"]["caption_rect"])),
        ("shorts_banned_y", f"y = {sh['safe_zones']['banned_legacy_caption_y']}"),
        ("longform_title_safe", str(lf["safe_zones"]["title_safe_rect"])),
        ("longform_host_rect", str(lf["safe_zones"]["host_protected_rect"])),
        ("longform_caption_rect", str(lf["safe_zones"]["caption_rect"])),
        ("bundled_font_path", font["bundled_font_path"]),
        ("bundled_font_family", font["bundled_font_family"]),
        ("caption_size_steps", " -> ".join(str(x) for x in font["size_steps_px"]) + " px"),
        ("caption_max_width", f"{font['max_width_px']} px"),
        (
            "r02_duck_filter",
            f"threshold={duck['threshold']}:ratio={duck['ratio']}:attack={duck['attack_ms']}"
            f":release={duck['release_ms']}:knee={duck['knee']}",
        ),
        ("r02_music_gain", f"{duck['music_gain_db']} dB"),
        ("r02_eq_freq", f"{duck['eq_freq_hz']} Hz"),
        ("r02_eq_gain", f"{duck['eq_gain_db']} dB"),
        ("r02_measured_duck", f"{duck['measured_duck_db_range'][0]}–{duck['measured_duck_db_range'][1]} dB"),
        ("r02_expected_duck", f"{duck['expected_duck_db_range'][0]:.1f}–{duck['expected_duck_db_range'][1]:.1f} dB"),
        ("shared_brand_max_ratio", f"shared_brand_max_ratio: {ar['shared_brand_max_ratio']:.2f}"),
        ("pose_repeat_max", f"**`{ar['same_pose_expression_max_within_window']}`** repeats"),
        ("pose_repeat_window", f"**`{ar['pose_repeat_window_scenes']}`-scene window**"),
        ("min_layouts_longform", f">= {ar['min_layouts_longform']}"),
        ("min_layouts_shorts", f">= {ar['min_layouts_shorts']}"),
        ("unique_plate_min", f">= {int(round(ar['unique_plate_min_ratio'] * 100))}%"),
        ("av_sync_fail_ms", f"> {int(qa1['av_sync_fail_ms'])} ms"),
        ("start_pts_warn_ms", f"<= {int(qa1['start_pts_warn_ms'])} ms"),
        ("halo_score_max", f"halo_score <= {qa6['halo_score_max']}"),
        ("horizon_diff_max", f"<= {qa6['horizon_diff_max']}"),
    ]

    for label, token in expected_tokens:
        if token not in rules_text:
            errors.append(f"Drift detected for '{label}': expected token '{token}' not found in rules doc")

    return errors


def check_skill_pins(
    skill_files: Iterable[str | Path],
    config_path: str | Path = CONFIG_PATH,
) -> list[str]:
    """Check that every listed skill file pins constitution_version == constitution_config.json['version']."""
    cfg = load_config(Path(config_path))
    expected_version = str(cfg["version"])
    errors: list[str] = []
    pattern = re.compile(r'constitution_version\s*:\s*["\']?([0-9]+\.[0-9]+\.[0-9]+)["\']?')

    for sf in skill_files:
        p = Path(sf)
        if not p.exists():
            errors.append(f"Skill file not found: {p}")
            continue
        text = p.read_text(encoding="utf-8")
        m = pattern.search(text)
        if not m:
            errors.append(f"{p.name}: missing 'constitution_version' pin (expected '{expected_version}')")
        elif m.group(1) != expected_version:
            errors.append(
                f"{p.name}: pinned constitution_version '{m.group(1)}' != config version '{expected_version}'"
            )
    return errors


def run_negative_drift_selftest(rules_text: str, cfg: dict) -> list[str]:
    """Ensure check_rules_against_config actually FAILS when a config threshold drifts."""
    mutated = copy.deepcopy(cfg)
    mutated["audio"]["r02_ducking"]["threshold"] = 0.03
    drift_errors = check_rules_against_config(rules_text, mutated)
    if not drift_errors:
        return ["Negative drift self-test FAILED: mutated threshold=0.03 did not trigger an error"]

    # Also test check_skill_pins positive + negative behavior
    with tempfile.TemporaryDirectory() as td:
        good_skill = Path(td) / "good_skill.md"
        bad_skill = Path(td) / "bad_skill.md"
        good_skill.write_text(f'---\nname: good\nconstitution_version: "{cfg["version"]}"\n---\n', encoding="utf-8")
        bad_skill.write_text('---\nname: bad\nconstitution_version: "2.1.0"\n---\n', encoding="utf-8")
        if check_skill_pins([good_skill], CONFIG_PATH):
            return ["Negative skill-pin self-test FAILED: matching skill pin returned errors"]
        if not check_skill_pins([bad_skill], CONFIG_PATH):
            return ["Negative skill-pin self-test FAILED: mismatched skill pin 2.1.0 was not caught"]
    return []


def main() -> int:
    cfg = load_config(CONFIG_PATH)
    rules_text = RULES_PATH.read_text(encoding="utf-8")
    all_errors: list[str] = []

    schema_errs = validate_all_schemas()
    all_errors.extend(schema_errs)

    consistency_errs = check_rules_against_config(rules_text, cfg)
    all_errors.extend(consistency_errs)

    # Check bundled OFL font exists
    font_path = REPO_ROOT / cfg["bundled_font_path"]
    if not font_path.exists():
        all_errors.append(f"Bundled font missing on disk: {font_path}")

    skill_files = sorted((CONSTITUTION_DIR / "skills_pinned").glob("*.md"))
    if len(skill_files) < 3:
        all_errors.append(f"Expected >= 3 pinned skill files in skills_pinned/, found {len(skill_files)}")
    else:
        all_errors.extend(check_skill_pins(skill_files, CONFIG_PATH))

    selftest_errs = run_negative_drift_selftest(rules_text, cfg)
    all_errors.extend(selftest_errs)

    word_count = len(rules_text.split())
    report = {
        "status": "FAIL" if all_errors else "PASS",
        "config_version": cfg["version"],
        "rules_word_count": word_count,
        "rules_max_words": cfg["constitution_doc"]["max_words"],
        "schemas_validated": len(SCHEMA_EXAMPLE_PAIRS),
        "skills_pinned_checked": len(skill_files),
        "bundled_font_exists": font_path.exists(),
        "negative_drift_selftest": "PASS" if not selftest_errs else "FAIL",
        "errors": all_errors,
    }
    print(json.dumps(report, indent=2))
    return 0 if not all_errors else 1


if __name__ == "__main__":
    sys.exit(main())

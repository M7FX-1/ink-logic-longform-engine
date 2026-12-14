# Changelog — Ink & Logic Editing & Animation Constitution

## v2.2.0 (2026-12-14) — Independent Review Fixes, Benchmarks & 3-File Architecture
- **F-A (Render Speed & 30 fps Data Decision):**
  - Upgraded `R-11` (`RECIPES.md` + `patches_v2.2/r11_fast_multiplane.py`) with one-time premultiplied RGBA layer caching (`prepare_cached_layer`), halo-safe `uint16` fixed-point Porter-Duff Over (`~0.44–0.47 s/fr`, `3.8–4.0×` faster than verbatim `1.80 s/fr`), optional `fast_pil=True` (`~0.32 s/fr`, `5.5×` faster), and deterministic static-frame reuse (`FrameReuseCache`, `< 0.01 ms/fr` on cache hits).
  - Benchmarked identical 10-second Shorts at 30 fps vs. 60 fps (`SSIM = 0.986`, `1.98×` render cost, `+19%` size); set **`30 fps` as the data-backed default** for Shorts and Long-Form (keeping `60 fps` as an opt-in kinetic override) and enabled multi-chunk Shorts (`1–4` hard-cut chunks) with per-chunk ASS timestamp slicing/offsetting (`R-04` `chunk_start_s`/`chunk_end_s`) and `R-15` `plan_chunks()` checking `transition_in.type == "hard_cut"`.
- **F-B (`R-02` Stereo Preservation & Measured Real-Narration Ducking):**
  - Inserted `aformat=channel_layouts=stereo` before `[1:a]asplit=2[vo_sc][vo_mix]` in `R-02` to guarantee stereo output on both FFmpeg `5.1.x` and `6.1.x`.
  - Swept `sidechaincompress` on real Gemini TTS (`041_Airplane_Windows`) and Long-Form (`L01_4_Mocked_Scientists`) narrations; updated `R-02` and `constitution_config.json` to `threshold=0.06:ratio=3.5:attack=20:release=350:knee=2.8:makeup=1:detection=rms` (measured `6.77–7.69 dB` active-speech ducking, `< 0.9 dB` pause residual) with automated stereo + duck-depth test (`patches_v2.2/test_r02_stereo_and_duck.py`).
- **F-C (Real JSON Schemas, Full Example & Honest Status Vocabulary):**
  - Added 7 Draft 2020-12 JSON Schemas (`constitution/schemas/*.schema.json`), full 6-scene / 64-word `constitution/examples/timeline_full.json` (validated live through `jsonschema`, `R-14`, `R-12`, `R-22`, and `R-26`), and companion examples validated in `R-28`.
  - Replaced the truncated inline `timeline.json` in `EDITING_ANIMATION_CONSTITUTION.md` with file references.
  - Redefined `RECIPES.md` status vocabulary to strict 3-tier (`verified` / `ran` / `unverified`) with exact FFmpeg version (`5.1.9-0+deb12u1 (CI: 6.1.1)` or `N/A (Python)`) logged on all 29 recipes (`27 verified | 0 ran | 2 unverified | 0 pending`).
- **F-D (Sources Audit & N400 Purge):**
  - Audited all `111` link occurrences (`96` unique URLs) into `constitution/sources_audit.md` (`0` `google.com/search?q=` wrapped links; `35` `supports`, `8` `partly supports`, `2` `does not support`, `51` weak sources purged and converted to `[heuristic]`).
  - Purged the N400 ERP overclaim for `1.0 s` minimum scene length and published the clean companion `constitution/EVIDENCE.md`.
- **F-E (3-File Split & Automated Drift Guard):**
  - Split the constitution into (1) `EDITING_ANIMATION_CONSTITUTION.md` (**`2,899` words `<= 3,000`**, plain language, `0` URLs/`[heuristic]`/LaTeX), (2) `constitution_config.json` (single source of truth for all thresholds), and (3) `EVIDENCE.md`.
  - Added `constitution/tests/test_constitution_consistency.py` verifying schema parity, rules-vs-config numeric consistency, bundled font presence, negative drift self-test, and pinned skill versions (`3/3` PASS).
- **F-F (Housekeeping):**
  - Confirmed no `review_log_1.md` duplicate exists; included full `constitution/validation_report.md` in all deliverables.
- **Owner Decisions #1–#4:**
  - **#1 (Host 3A):** `R-26` collapses `motif: true` / `char_host3a_*` into 1 shared entity under `< 10%` and enforces `<= 2` exact `(pose_id, expression_id)` repeats within any rolling 6-scene window.
  - **#2 (Bundled OFL Font):** Bundled `./assets/fonts/Poppins-Bold.ttf` (`155,996 B`); verified `68 -> 60 -> 54 px` auto-shrink and live `R-15` burn-in (`0 px` UI leak).
  - **#3 (Rhubarb CI + RMS Fallback):** Long-Form-only GitHub Actions Rhubarb `v1.14.0` install + 2-second `-r pocketSphinx` WAV smoke test + deterministic RMS mouth-flap fallback (`R-07`).
  - **#4 (Skills Pinned to `2.2.0`):** Updated `ink-logic-motion-animator`, `ink-logic-video-editor`, and `lineart-shorts-factory` to pin `constitution_version: "2.2.0"` and read the rules/config directly without copying text, enforced by `test_constitution_consistency.py`.

---

## v2.1.0 – v2.1.4 (2026-12-13) — Initial Multi-Round Constitution Build
- Built initial `v2.1` constitution from 6 sourced research tracks (`research/01..06_*.md`), 29 recipes (`R-01`..`R-28` + `R-02b`), and closed 42 findings across 6 Critic review rounds (`70 -> 87 -> 97 -> 89 -> 94 -> 99`).

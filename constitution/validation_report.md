# Ink & Logic Constitution v2.2.0 — Full-Suite Validation Report

- **Date:** 2026-12-14
- **Constitution Version:** `v2.2.0` (`constitution/constitution_config.json`)
- **Sandbox Environment:** Debian 12 Linux (`FFmpeg 5.1.9-0+deb12u1`, `Python 3.11.2`, Pillow, NumPy, `jsonschema 4.23.0`)
- **Target CI Environment:** `ubuntu-24.04` (`FFmpeg 6.1.1`, `Rhubarb Lip Sync v1.14.0` Long-Form CI only)
- **Final 29-Recipe Tally:** **27 `verified`**, **0 `ran`**, **2 `unverified`** (`R-07`, `R-25`), **0 `pending_validation`**.

## Required Test Suite Results

1. **Constitution Consistency & Skill Pinning (`tests/test_constitution_consistency.py`):**
   - Full suite: **`PASS`** (`config_version="2.2.0"`, `rules_word_count=2899 <= 3000`, `schemas_validated=7`, `bundled_font_exists=true`, `negative_drift_selftest="PASS"`, `errors=[]`).
   - `check_skill_pins()` on `constitution/skills_pinned/*.md` (3 files): **`PASS`** (`0` errors on `"2.2.0"`); negative drift test on temp skill file pinning `"2.1.0"`: **`FAIL` caught** (`bad_skill_210.md: pinned constitution_version '2.1.0' != config version '2.2.0'`).
2. **R-02 Stereo & Real-Narration Ducking (`patches_v2.2/test_r02_stereo_and_duck.py`):**
   - `Gemini_TTS_041`: **`PASS`** (`channels=2`, L-R diff RMS=`-41.64 dBFS`, `active_duck=7.69 dB` in `[6.0, 8.0]`, `pause_duck=0.77 dB`).
   - `LongForm_L01`: **`PASS`** (`channels=2`, L-R diff RMS=`-41.50 dBFS`, `active_duck=7.47 dB` in `[6.0, 8.0]`, `pause_duck=0.90 dB`).
3. **R-04 Poppins-Bold Shrink & Live R-15 Burn-In (`patches_v2.2/test_r04_poppins_shrink.py`):**
   - **`PASS`**: `Poppins-Bold.ttf` (`155,996 bytes`, `Poppins Bold`) verified; `68 -> 60 -> 54 px` shrink (`662 / 697 / 698 px <= 720 px`) + 3-chunk split verified; live `R-15` burn-in `24,556 bytes`, `12,410 px` burned, `bbox=[289,1387,693,1429]`, `right_ui_leak(x>=888)=0 px`.
4. **R-26 Owner Decision #1 (Host 3A Motif Entity Collapse & Rolling Pose Cap):**
   - Positive: Host 3A with 4 different expressions (`motif: true`) collapsed to **1 entity** (`< 10%` cap) with varied `(pose_id, expression_id)` across 6 scenes -> **`PASS`** (`rc=0`).
   - Negative: Repeating identical `(pose_id='explain', expression_id='neutral')` 3 times within 6 consecutive scenes -> **`FAIL` caught** (`rc=1`).
5. **R-28 JSON Schema Suite (`jsonschema` Draft 2020-12) & End-to-End Example Chain:**
   - **`7/7 PASS`**: All 7 examples in `constitution/examples/` validated against `constitution/schemas/*.schema.json` (`rc=0`).
   - `constitution/examples/timeline_full.json` passed verbatim through **`R-14`** (`6` scenes, `600` frames), **`R-12`** (`PASS`), **`R-22`** (`PASS`), and **`R-26`** (`PASS`).

## 29-Recipe Verification Matrix

| Recipe | Status | FFmpeg Version | Verification Check & Measured Result |
| :--- | :--- | :--- | :--- |
| **R-01** | `verified` | `5.1.9-0+deb12u1 (CI: 6.1.1)` | LF=-14.1 LUFS/-5.2 dBTP (PASS), SH=-15.1 LUFS/-6.2 dBTP (PASS), 48kHz stereo WAV |
| **R-02** | `verified` | `5.1.9-0+deb12u1 (CI: 6.1.1)` | Verbatim script: 2ch 48kHz 6.00s (looped 2s bed under 6s VO); real-narration ducking test PASS (7.69 dB / 7.47 dB, L-R -41.6 dBFS) |
| **R-02b** | `verified` | `5.1.9-0+deb12u1 (CI: 6.1.1)` | Mixed 2 SFX into 48kHz stereo PCM WAV (1,152,078 bytes, rc=0) |
| **R-03** | `verified` | `5.1.9-0+deb12u1 (CI: 6.1.1)` | v2.2 R1 (`V22-R1-03`): real Gemini TTS WAV default `fps=30` -> `5,740,800` samples (`mod 1600==0`, `syl1=100.0ms`, `tail=80.0ms`); `fps=60` -> `5,734,400` samples (`mod 800==0`, `rc=0`) |
| **R-04** | `verified` | `5.1.9-0+deb12u1 (CI: 6.1.1)` | v2.2 R1 (`V22-R1-02`): `Poppins-Bold` `68->60->54 px`, SRT valid/invalid, `build_shorts_ass(chunk_start_s=2.0, chunk_end_s=4.0)` emitted ONLY `CHUNK ONE` at `0:00:00.20..0:00:01.80` (`rc=0`) |
| **R-05** | `verified` | `5.1.9-0+deb12u1 (CI: 6.1.1)` | Generated proof_shorts_safezone.png (1080, 1920) and proof_longform_safezone.png (1920, 1080) (rc=0) |
| **R-06** | `verified` | `N/A (Python)` | silence_floor=1.1950s, stress_frame=123, 3 cuts (2 beat_jcut + 1 chapter_gate, rc=0) |
| **R-07** | `unverified` | `5.1.9-0+deb12u1 (CI: 6.1.1)` | Python RMS mouth-flap fallback verified live on real L01 narration (20 cues, engine=rms_fallback, rc=0); rhubarb v1.14.0 CLI binary absent in sandbox (verified in Long-Form CI step) |
| **R-08** | `verified` | `N/A (Python)` | Generated 3 premultiplied RGBA 512x512 boil frames; hold_frames_for_fps(30/60) & ping-pong sequence verified (rc=0) |
| **R-09** | `verified` | `N/A (Python)` | dx_per_frame=5.625 (s=1.0), 2.8125 (s=0.5), stepped_root_x=145.0, foot_pin_root_x=460.0 (rc=0) |
| **R-10** | `verified` | `5.1.9-0+deb12u1 (CI: 6.1.1)` | 4-tuple=(64.19,-24.07,0.096,1.080), subpixel_pan_zoom=(1920, 1080), zoompan=80,074B (rc=0) |
| **R-11** | `verified` | `N/A (Python)` | Cached 5-plane fast compositor: (1080, 1920, 3) uint8 RGB in 460.5 ms/frame (W+H overscan passed, rc=0) |
| **R-12** | `verified` | `N/A (Python)` | PASS on constitution/examples/timeline_full.json + asset_manifest_example.json (0 errors, rc=0) |
| **R-13** | `verified` | `N/A (Python)` | White-matte halo flagged (0.636, ok=False) -> decontaminated (0.111, ok=True, rc=0) |
| **R-14** | `verified` | `N/A (Python)` | OK: resolved 6 scenes, total_frames=600 on constitution/examples/timeline_full.json (rc=0) |
| **R-15** | `verified` | `5.1.9-0+deb12u1 (CI: 6.1.1)` | v2.2 R1 (`V22-R1-01`/`V22-R1-02`): `plan_chunks()` never split at `cross_dissolve` `sc_02` (`starts=[0,60,180]`); `chunk_01.mp4` (`17,552B`) burned `2,955 px` in `[377,1389,601,1415]`, `right_ui_leak=0 px` (`rc=0`) |
| **R-16** | `verified` | `5.1.9-0+deb12u1 (CI: 6.1.1)` | Lossless chunk concat + single-pass 384k AAC-LC mux -> r16_final.mp4 (214,945B, rc=0) |
| **R-17** | `verified` | `5.1.9-0+deb12u1 (CI: 6.1.1)` | Standalone BT.709 H.264/AAC + pinned fontsdir ASS burn-in -> r17_youtube.mp4 (221,102B, rc=0) |
| **R-18** | `verified` | `5.1.9-0+deb12u1 (CI: 6.1.1)` | QA-01 PASS on r16_final.mp4 (nb_frames=180, av_delta_ms=0.0, pts_delta_ms=0.0, rc=0) |
| **R-19** | `verified` | `5.1.9-0+deb12u1 (CI: 6.1.1)` | QA-02 WARN on r16_final.mp4 (I=-14.1 LUFS, TP=-5.1 dBTP, LRA=2.1 LU, rc=0) |
| **R-20** | `verified` | `5.1.9-0+deb12u1 (CI: 6.1.1)` | QA-03 PASS on r16_final.mp4 (0 gaps, rc=0); FAIL on 2.8s dead-air fixture (rc=1) |
| **R-21** | `verified` | `5.1.9-0+deb12u1 (CI: 6.1.1)` | QA-04 clean=PASS (errors=[], rc=0); 2.5s trailing-EOF freeze=FAIL (['freeze 1.0..3.5s (>1.0s)'], rc=1) |
| **R-22** | `verified` | `N/A (Python)` | QA-05 PASS on timeline_full.json (0 overlaps, WCAG verified, rc=0); Shorts burned-caption overlap rejected (rc=1) |
| **R-23** | `verified` | `N/A (Python)` | QA-06 fg_frame vignette PASS (rc=0); opaque-center fg_frame FAIL (rc=1); OOB hero_prop <70% FAIL (rc=1) |
| **R-24** | `verified` | `5.1.9-0+deb12u1 (CI: 6.1.1)` | Mode B scene-midpoint sheet (15,530B) + Mode A fallback (13,226B, rc=0) |
| **R-25** | `unverified` | `5.1.9-0+deb12u1 (CI: 6.1.1)` | remotion CLI and headless Chromium absent in sandbox (npx --no-install remotion --version rc=1) |
| **R-26** | `verified` | `N/A (Python)` | timeline_full.json PASS; Owner Decision #1: 4 Host 3A expressions collapsed to 1 entity (<10%) PASS (rc=0); 3x identical (pose_id,expression_id) in 6 scenes FAIL (rc=1) |
| **R-27** | `verified` | `N/A (Python)` | Evaluated none + all 14 active closed-form motion presets (15/15 OK; bob_sea dy=3.56px, spin_dial rot=22.5deg) |
| **R-28** | `verified` | `N/A (Python)` | 7/7 Draft 2020-12 JSON schemas validated against constitution/examples/* PASS (rc=0) + timeline_full.json passed R-14, R-12, R-22, R-26 |

## v2.2 Round 1 Re-Validation Note (`V22-R1-01`..`V22-R1-03`)

- **Date:** 2026-12-14
- **`R-03` (`V22-R1-03`):** Real Gemini TTS WAV (`119.851 s`): default `fps=30` -> `5,740,800` samples (`mod 1600 == 0`, `3,588` frames, `syl1=100.0 ms`, `tail=80.0 ms`, `rc=0`); explicit `fps=60` -> `5,734,400` samples (`mod 800 == 0`, `7,168` frames, `rc=0`).
- **`R-15` (`V22-R1-01`):** `plan_chunks()` on 4-scene timeline (`sc_02` = `cross_dissolve`) produced `starts=[0, 60]` (`req=2`) and `starts=[0, 60, 180]` (`req=3, 4`), never splitting at `sc_02` (`frame 120`).
- **`R-04` + `R-15` (`V22-R1-02`):** `build_shorts_ass(..., chunk_start_s=2.0, chunk_end_s=4.0)` emitted 1 `Dialogue:` (`0:00:00.20,0:00:01.80`, `"CHUNK ONE"`, excluding `"CHUNK ZERO"`); live 60-frame burn-in (`chunk_01.mp4`, `17,552 B`) rendered `2,955` white glyph pixels at `t=1.0 s` in `bbox=[377, 1389, 601, 1415]` with `0 px` in `x >= 888`.
- **`tests/test_constitution_consistency.py`:** `PASS` (`skills_pinned_checked=3`, `rules_word_count=2899`, `schemas_validated=7`, `rc=0`).
- **Final Tally:** `27 verified | 0 ran | 2 unverified (R-07, R-25) | 0 pending`.

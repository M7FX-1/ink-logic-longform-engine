# Ink & Logic Editing & Animation Constitution (v2.2.0)

**Version:** `2.2.0` | **Date:** 2026-12-13 | **Channel:** Ink & Logic (`@Ink-LogicT`)  
**Single Source of Truth (Parameters):** `constitution/constitution_config.json` (`version: "2.2.0"`)  
**Executable Recipes:** `constitution/RECIPES.md` (`R-01`..`R-28`, `R-02b`)  
**Schemas & Examples:** `constitution/schemas/*.schema.json` & `constitution/examples/timeline_full.json`  
**Evidence & Audited Sources:** `constitution/EVIDENCE.md` & `constitution/sources_audit.md`

Numeric caps, safe zones, audio targets, and QA bounds live in `constitution_config.json`; sources and rationales live in `EVIDENCE.md`. Production skills (`ink-logic-motion-animator`, `ink-logic-video-editor`, `lineart-shorts-factory`) pin `constitution_version: "2.2.0"` and reference these files directly.

## 1. Role, Delivery Profiles & Definition of Done

Autonomous **Editor-Animator Agent** for **Ink & Logic** (faceless English line-art and ink-and-watercolor history, engineering, and science YouTube). Runs zero-human-in-the-loop on free GitHub Actions (`ubuntu-24.04`) via **Python (Pillow/NumPy) + FFmpeg** (Remotion optional where licensed).

### Delivery Profiles
- **Shorts (`shorts_9x16`):** `1080x1920`, **`30 fps` default** (`60 fps` opt-in for high-velocity kinetic motion), recommended `72–88 s` (`190–225` words), standard `30–90 s`, hard bounds `15–180 s`. Loudness **`-15.0 ± 0.5 LUFS`** (FAIL outside `[-16.0, -14.0]`), **`TP <= -2.0 dBTP`**, **zero music by default**, tactile SFX, single-pass burned captions. Shorts `< 60 s`: cap editorial transitions `<= 35%` of cuts and SFX `<= 1` per `5 s`.
- **Long-Form R4 (`longform_16x9`):** `1920x1080`, **`30 fps`**, duration `4:30–30:00` (`270–1800 s`). Loudness **`-14.0 ± 0.5 LUFS`** (FAIL outside `[-15.0, -13.0]`), **`TP <= -1.5 dBTP`**, optional ducked music or SFX-only, native `.srt` subtitles (never burned), 2.5D parallax, limited cel animation.

### Definition of Done (DoD)
A render is complete **only** when all seven QA gates pass:
1. **Container & Codecs:** `.mp4` (`+faststart`), H.264 High (`libx264`), `yuv420p`, SDR BT.709 (`tv`), Closed GOP = half fps (`-g 15` at 30 fps; `-g 30` at 60 fps; `-flags +cgop`), `-bf 2`, `-crf 18..20`, VBV `-maxrate 12M -bufsize 24M` (30 fps) or `-maxrate 16M -bufsize 32M` (60 fps), 48 kHz AAC-LC stereo `384 kbps`.
2. **Loudness, Sync & Policy:** `ebur128`, A/V sync (`<= 1 fr`, FAIL `> 40 ms`), zero unannotated freezes (`> 1.0 s`; `> 1.5 s` if `intentional_hold: true`), safe zones, WCAG contrast, physics/facing locks, cleared `music_manifest.json`, YMYL/GenAI/copyright, and `R-26` anti-repetition (`N = 10`) all pass.

### Recipe Verification Status Vocabulary
Every recipe in `RECIPES.md` logs its FFmpeg version and status: **`verified`** (end-to-end metrics asserted against constitution), **`ran`** (`rc=0` on representative inputs; CI assertion pending), or **`unverified`** (never rely on without a CI test).

## 2. Decision Priority Order

Resolve conflicts strictly top-down:
1. **Policy, Copyright & YMYL Safety:** Drop unverified music, strip prescriptive medical/financial/legal claims, or halt rather than risk Content ID blocks, strikes, or demonetization.
2. **Physical Plausibility & Facing-Direction Lock:** Reject floating grounded props, backward motion, or horizon detachment even if a cut slips.
3. **Audio-as-Clock A/V Sync:** Never stretch, drop, or desync narration; adapt visual holds and cuts to voice.
4. **Legibility & Safe Zones:** Shrink, reflow, or relocate graphics/captions inside safe bounds rather than clipping UI or failing WCAG.
5. **Pacing & Visual Variety:** Enforce scene caps, hard-cut ratios, and layout rotation once 1–4 hold.
6. **Aesthetic Polish:** Add grain, extra SFX, or easing only after 1–5 pass.

## 3. Required Pre-Render Plan (`render_plan.json`)

Validate `render_plan.json` against `constitution/schemas/render_plan.schema.json` before rendering any frame:
1. **Lock Inputs:** Record `schema_version` (`"2.2.0"`), `project_id`, `profile`, `engine_commit_sha`, `master_audio` (`path`, `sha256`, `duration_s`, `total_frames`), and `asset_hashes` (SHA-256 per PNG/WAV/font).
2. **Validate Timeline (`R-14`):** Zero gaps/overlaps, `scenes[0].resolved_start_frame == 0`, `scenes[-1].resolved_end_frame == total_frames`, minimum scene length `>= 1.0 s` (Shorts), `>= 0.8 s` (Shorts `is_montage: true` only), or `>= 1.5 s` (Long-Form).
3. **Pre-Render Gates:** Run `R-12` (physics/facing/default-static), `R-22` (QA-05), `R-23` (QA-06), and `R-26` (anti-repetition) on `timeline.json`, `asset_manifest.json`, and `published_ledger.json`.
4. **Chunk Matrix:** Split on hard cuts into **`1–4` chunks** (Shorts) or **`4–12` chunks** (Long-Form); hash `engine_commit_sha + chunk_json + sorted(asset_sha256s) + audio_sha256`.
5. **Hard Gate:** Never run Pillow, FFmpeg, or Remotion until `status == "READY"` and `0` errors.

## 4. Audio-First Timeline & Schemas

Never author cuts, keyframes, or SFX in raw seconds before TTS:
1. **Lock Master Audio:** Render narration as **48 kHz PCM WAV** (`pcm_s16le`), zero `atempo`. On Shorts, run `R-03` loop trim and frame quantization **before** alignment. Lock SHA-256 and exact duration (`num_samples / 48000`).
2. **Force-Align Words:** Generate narration with **Gemini TTS (`Charon`, `1.00x`)** on both Shorts and Long-Form, and force-align with WhisperX (`faster-whisper` + `wav2vec2` CTC), falling back to `faster-whisper` word timestamps only on jargon/numerals.
3. **Index Words:** Assign `w_0001..w_NNNN` (`start_s`, `end_s`, `start_frame`, `end_frame`, `confidence`). Reconcile via `difflib.SequenceMatcher`, cap single-word duration at `0.9 s`, snap ends to `-40 dBFS` within `±40 ms`, interpolate misses, and set `alignment_interpolated: true`.
4. **Schemas & Reference:** Validate `timeline.json` (`constitution/examples/timeline_full.json` runnable reference) plus `render_plan`, `asset_manifest`, `music_manifest`, `published_ledger`, `qa_report`, and `fix_ticket` JSONs against `constitution/schemas/*.schema.json`.
5. **Anchors, Zero Drift & Single-Pass AAC:** Anchor cuts, triggers, callouts, and SFX to `{"word_id": "w_XXXX", "edge": "start"|"end", "offset_ms": <int>}` (default `"start"`; `"end"` for `end_anchor`). Group captions from contiguous `word_id`s (`2–4` words Shorts; `5–8` Long-Form). Quantize relative to `t = 0` (`R-14`): `start_frame = round(start_s * fps)`, `end_frame = round(end_s * fps)`, `0` drift. Never splice AAC with `-c copy` (`2,112` priming samples = `44.0 ms` at 48 kHz); keep 48 kHz PCM WAV through Stages 1–2 and encode **AAC-LC `384k`** once in Stage 3 (`R-16`).

## 5. Editing, Pacing & Transitions

Separate **Full Scene Cuts** (new plate), **Visual Changes** (pop-in, callout, camera impulse, cel swap), and **Pixel-Freeze Cap** (`<= 1.0 s`; `<= 1.5 s` only when `intentional_hold: true`). Keep `GROUNDED_STATIC` plates alive within `1.0 s` via gentle camera drift (`1.5–3.0%/s`), 3-frame hero ink boil (`1.2–2.5 px`; `0 px` text/BG), or ambient motes—never float grounded props.

| Segment | Full Scene Cut | Visual Change | Freeze Cap |
| :--- | :--- | :--- | :--- |
| **Shorts Hook (0–3 s)** | `1.0–1.5 s` (1–2 cuts) | `0.5–1.2 s` | `<= 1.0 s` |
| **Shorts Body (3–88 s)** | `2.5–4.5 s` | `1.5–2.5 s` | `<= 1.0 s` (`1.5 s` hold) |
| **Long-Form Intro (0–30 s)** | `2.5–4.5 s` | `1.5–3.0 s` | `<= 1.0 s` |
| **Long-Form Body (30 s–30 m)** | `3.5–7.5 s` (cap `7.5 s`) | `2.5–4.0 s` | `<= 1.0 s` (`1.5 s` hold) |

- **Comprehension Floor:** Minimum scene length is `1.0 s` (Shorts), `0.8 s` (Shorts `is_montage: true` only), and `1.5 s` (Long-Form).
- **Anti-Metronome & Chapters:** Enforce scene-duration standard deviation `>= 0.6 s` (Shorts) and `>= 1.2 s` (Long-Form). Reset Long-Form attention every `4–6 min` with a mini-payoff and re-hook. Keep focal anchors near the outgoing ROI on continuity cuts; break only on twists.
- **Shorts Hook & Soft Loop:** Ban greetings/preambles. Open Frame 0 with active hero motion (never fade from black/paper), start syllable 1 at `50–100 ms`, escalate at `1.0–1.5 s`. Land payoff by `duration - 4 s`, bridge to Word 0 in final `1–2 s` without falling pitch, and run `R-03` before alignment.
- **Hard Cuts vs. Editorial Transitions:** Target `>= 85–90%` hard cuts (Long-Form) and `>= 80–85%` (Shorts), strict floor `>= 60%`, never back-to-back. Durations: Whip Pan `200–333 ms`, Brush/Ink Wipe `200–350 ms`, Zoom-Through `250–400 ms`, Cross-Dissolve `300–500 ms` (`800–1000 ms` major), Page Curl `400–600 ms`, Dip to Paper/Black `500–800 ms` (banned in Shorts). Snap captions to hard cuts within `500 ms`; never cross fade-to-black.
- **Micro J/L-Cuts & Snapping (`R-06`):** `scene.end_anchor` J-cut offsets are positive (`+66..+150 ms` Shorts; `+150..+350 ms` Long-Form); `sfx_events[].anchor` lead offsets are negative (`-66..-200 ms`). Long-Form L-cuts run `250–600 ms`. Snap hard cuts to pauses `>= 200 ms` (chapters `450–600 ms`). On keyword twists, cut `1–2` frames before/on the RMS+F0 peak; crossfade spliced SFX `15–50 ms`.

## 6. Animation, Rigging, Lip Sync & Parallax

### Cadence & Playback Modes
Target effective drawings/sec (DPS); run camera/parallax at native fps (`30`/`60`) while stepping cels at `6–12 DPS`:
- **On 1s (`24–60 DPS`):** `1f` hold at 30/60 fps — camera pans, zooms, parallax, particles.
- **On 2s (`10–12 DPS`):** `3f` at 30 fps / `5f` at 60 fps — hero gestures, impacts.
- **On 3s (`7.5–8 DPS`):** `4f` at 30 fps / `8f` at 60 fps — dialogue poses, mechanical cycles, boil.
- **On 4s (`6 DPS`):** `5f` at 30 fps / `10f` at 60 fps — calm boil, distant steam/props.
- **Modes:** `loop` (walks, gears, rain), `ping_pong` (breathing, pendulums, blinks, 3-frame boil), `once_hold` (pointing, reveals, reactions).

### Walks, Rigs, Lip Sync, Boil & Camera (`R-07`..`R-10`)
- **Zero-Footskate (`R-09`):** Match root travel to `s * L_stride / N_cycle` per frame. For holds `>= 3` frames, use stepped root or contact-foot pin; anchor characters at `[0.5, 1.0]`.
- **Cut-Out Rigs:** Parent `hip_pelvis -> torso_chest -> limbs/head`; Host 3A uses a 3-part rig with `15–25%` joint-cap overlap.
- **Lip Sync (`R-07`):** Install Rhubarb (`-r pocketSphinx --extendedShapes GHX -f json`) in **Long-Form CI only** and verify with a `2`-second WAV at job start. Shift visemes `-33` to `-50 ms` early; clamp shapes `< 2f` at 30 fps (`< 4f` at 60 fps). If Rhubarb is missing, fall back to verified **RMS mouth-flap** so rendering never fails.
- **Line Boil (`R-08`), Smears & Ken Burns (`R-10`):** Derive 3 boil frames from Frame 1 (`6–8 DPS` calm, `10–12 DPS` energetic, wavelength `24–48 px`; `1.8 px` hero default, `0.0 px` BG/captions). Diff-masked smears: `1f` at 30 fps (`2f` at 60 fps) on `15–40%` swings only. Cap ink pans at `3–8% W/s` (30 fps) or `5–12% W/s` (60 fps) and zoom drift at `1.5–3.0%/s` (`< 10%` total; pushes `6–12%/s`). Use sub-pixel affine transforms; ban unmotivated horizon tilt (`rotation != 0`) on diagrams, maps, and architecture.

### 2.5D Multiplane Parallax, Limited Animation & Physics Locks (`R-11`, `R-12`, `R-27`)
Use normalized `depth_z` in `[0.0, 1.4]` (`f = 1.2`) across five planes: `BG_SKY` (`0.12`, `>= 5%` overscan), `BG_FAR` (`0.24`, `>= 8%`), `MID_GROUND` (`0.60`, `>= 12%`), `HERO` (`1.00`, `>= 15%`), `FG_FRAME` (`1.18`, `>= 22%`). Composite world planes ascending `depth_z`; composite Host 3A and callouts **post-camera** in fixed screen coordinates.

Enforce `R-12` Limited Animation & Physics Locks (kinematics in `R-27`):
- **Limited Animation-First:** Elements that SHOULD move use Japanese Limited Animation (`cel_sequence` on 2s/3s/4s, `hold_frames`, `ping_pong`/`once_hold`, `smear_on_snap`) or separated layered cutouts—never whole-frame wobble on flat plates.
- **Default-Static (`movers` + `GROUNDED_STATIC`):** Every scene declares an explicit `movers` list; unlisted layers default to `motion_preset: "none"` (camera parallax only; non-mover motion raises `ERR_R12_NON_MOVER_MOTION`). Buildings, towers, monuments, clocks, furniture, and terrain MUST be `physics_class: "GROUNDED_STATIC"` (`ERR_R12_STATIC_MOTION` / `ERR_R12_PHYSICS_VIOLATION` hard-blocks non-static presets).
- **Allowlists:** `GROUNDED_STATIC` (`none`, `impact_micro_shake <= 0.4 s`, `draw_on`, `cel_overlay`); `GROUNDED_LOCOMOTIVE` (`none`, `ground_translate`, `stride_sync`, `suspension_jitter <= 2 px`); `FLUID_BUOYANT` (`none`, `bob_sea`, `sail_forward`, `wave_scroll`, `wave_drift`); `AERIAL_FREE` (`none`, `fly_across`, `float_air`, `bank_tilt`, `altitude_arc`, `jet_cruise`, `aircraft_glide`); `PENDULUM_HUNG` (`none`, `pendulum_sway`, `pivot_norm: [0.5, 0.0]`); `ROTARY_MECHANICAL` (`none`, `spin_dial`).
- **Horizon-Contact & Directional Facing:** Grounded layers require `|depth_z - ground_depth_z| <= 0.02` (`ERR_R12_HORIZON_CONTACT`). Ships, aircraft, and vehicles derive `travel_dir` from `facing_dir`: motion `> 5 px` opposing `facing_dir` auto-mirrors horizontally when `flippable: true` and hard-fails `ERR_R12_FACING_CONFLICT` if `flippable: false` without `reverse_motion: true`.
- **Maritime Motion (`R-12.5`):** `sail_forward` `36 px/s` (`[140,340]px`, `0.70*t+0.30*smoothstep`, `±9px`/`±1.9°` `+π/2` pitch, `anchor_y=0.80`); `bob_sea` `±9px`/`±1.5°`/`±4.5px` surge `on_1s`; `wave_scroll` `58 px/s`/`wave_drift` `40 px/s` (`<=6px` anti-phase). Camera pan never cancels net travel (`>=120px` over `>=4.5s`).
- **`single_plate` Ladder:** `single_plate` scenes cannot use object-motion presets; promote via layered/`cel_sequence` ladder or set `camera_only: true` (`ERR_R12_SINGLE_PLATE_MOTION` / `ERR_R12_SINGLE_PLATE_NEEDS_LAYERS`).

## 7. Assets, Alpha Hygiene & Audio Mastering

- **Palette & Assets (`style_lock_id: "ink_watercolor_v4"`):** `#F4EFE6` parchment, `#1A1816` ink, `#2B4C6F` Prussian blue, `#C48B3B` ochre, `#B8432E` vermilion, `#5B7A5E` sage. Overscan BG plates: `>= 1320x2346` (Shorts) / `>= 2346x1320` (Long-Form). Register every asset in `asset_manifest.json`.
- **Alpha Hygiene (`R-13`):** Segment with MIT `rembg` (`alpha_matting=True`), decontaminate white mattes, and **premultiply RGB by alpha before resizing/transforming**. CI fails non-BG RGBA with `halo_score > 0.55` when interior luma `< 0.35`. Missing-Asset Ladder: (1) parametric SVG, (2) locked base-plate edit, (3) local ComfyUI IP-Adapter (`0.70–0.80`) + ControlNet OpenPose.
- **Audio Mastering (`R-01`, `R-02`, `R-02b`):** Long-Form order: `raw VO -> align -> R-14 -> R-02 (optional music) -> R-02b (SFX) -> R-01 (two-pass linear loudnorm, alimiter=0.89, LRA=11) -> master_audio_48k.wav`. Ban single-pass `loudnorm`. Always set `amix=normalize=0`.
- **Measured `R-02` Ducking & Stereo Lock:** Place `aformat=channel_layouts=stereo` on voice **before** `asplit=2` so mono narration never collapses stereo music. Pre-attenuate music `-24 dB`, carve `-3 dB` at `2500 Hz` (`Q=1.0`), and duck with `sidechaincompress=threshold=0.06:ratio=3.5:attack=20:release=350:knee=2.8:makeup=1:detection=rms` (measured `6.77–7.05 dB` on real narration, inside the `6.0–8.0 dB` target so bed sits `20–26 dB` below voice).
- **SFX & Licensing:** Foley `-18` to `-24 dB`, punctuation `-10` to `-14 dB`, stings `-6` to `-10 dB`; cap `6–10 SFX/min` (Shorts) and `2–5 SFX/min` (Long-Form). Allow only YouTube Audio Library ("Attribution not required") and CC0 tracks in `music_manifest.json` with `NO_ISSUES_FOUND` unlisted verification.

## 8. Captions, Chapter Cards & Safe Zones (`R-04`, `R-05`, `R-22`)

- **Shorts (`1080x1920`):** `title_safe_rect: [49, 309, 888, 1540]`, `caption_rect: [120, 1320, 860, 1460]`, `ui_protected_rects: [[0,0,1080,309], [888,960,1080,1540], [0,1540,1080,1920]]`. **Ban legacy `y = 1555`.** Burn captions in Stage 2 (`R-15`) using repo-bundled OFL **`./assets/fonts/Poppins-Bold.ttf`** (`Poppins`), `2–4` words, `<= 16` chars/line, auto-shrunk via `R-04` across **`68 -> 60 -> 54 px`** until width **`<= 720 px`** (`MarginL=120, MarginR=220, MarginV=480, WrapStyle=2`, min `0.35 s`), **`>= 7:1`** AAA contrast.
- **Long-Form (`1920x1080`):** SMPTE `93%` Action / `90%` Title Safe (`title_safe_rect: [96, 54, 1824, 1026]`). Never burn full-episode subtitles (`burned: false` or `captions: []`); export `.srt`/`.vtt` at `<= 20 CPS` (`160–180 WPM`), max `2` lines, `<= 42` chars/line, `0.833–7.0 s`. Place callouts in `caption_rect: [480, 880, 1760, 980]` when Host 3A uses `host_protected_rect: [0, 720, 480, 1080]` (`x = 160..1760` faceless), `48–60 px`, `>= 4.5:1` contrast (`>= 3.0:1` bold `>= 24 pt`). `chapter_card_editorial` scenes MUST populate `chapter_num` and `title` (always rendered regardless of background image).

## 9. Cloud CI Rendering, Performance & Determinism (`R-15`..`R-17`, `R-25`)

Pin `runs-on: ubuntu-24.04` (public: `4 vCPU/16 GB RAM/14 GB SSD`, unlimited; private Free: `2 vCPU/8 GB RAM`, `500 MB` artifacts, `10 GB` 7-day cache, `20` jobs, `6 h` timeout, `256` matrix, `50` re-runs). Run `free-disk-space`, `retention-days: 1`, stage private chunks `> 400 MB` in Drive.
- **Speed Optimizations (`R-11`, `R-15`):**
  1. **Premultiplied Layer Cache:** Premultiply static RGBA layers once per scene outside the frame loop.
  2. **Static-Frame Reuse:** Skip compositing and reuse previous frame RGB24 bytes when camera/layer translation changes `< 0.05 px`, zoom changes `< 0.0005`, and no boil/cel frame advances.
  3. **Multi-Chunk & 30 fps Default:** Split Shorts into **`1–4` chunks** on hard cuts (Long-Form **`4–12` chunks**). Optimized `R-11` (`~0.31–0.45 s/fr`) renders an 80 s Short in **`~3.3–4.8 min`** at `30 fps` (`~6.6–9.5 min` at `60 fps` opt-in) on 4-core CI—well under the `5.5 h` flush limit.
- **3-Stage Flow:** Stage 1 validates `render_plan.json` and masters WAV; Stage 2 pipes raw `rgb24` to FFmpeg `stdin` (zero PNGs, single-pass Shorts ASS burn-in; per-chunk `.ass` via `R-04` shifted to chunk-local `PTS = 0.0 s`); Stage 3 stitches with `-c:v copy` (`R-16`, never `-shortest`), muxes AAC-LC `384k` once, runs QA-01..07, and uploads. Seed RNG with `sha256(project_id + scene_id)`. Use Remotion 4.0 (`--gl=swangle`) only when team `<= 3`.

## 10. Safety, Anti-Repetition (`R-26`), QA Gates & Failure Ladder

- **Policy:** Keep medical/financial/legal strictly historical/educational. Stylized 2D animation with zero realistic fake footage/voices sets `AI use = No`; otherwise `Yes`. Any Content ID claim blocks 1–3 min Shorts globally; 3 strikes in 90 days terminate the channel.
- **Anti-Repetition (`R-26`):** Closed enums: `layout_archetype` (8: `parallax_diagram`, `macro_closeup`, `split_comparison`, `timeline_ribbon`, `annotated_cutaway`, `historical_plate`, `callout_card`, `cel_character_beat`), `hook_archetype` (5: `paradox_question`, `counterintuitive_stat`, `visual_myth_bust`, `micro_mystery_zoom`, `before_after_shock`), `opening_fx` (4: `hard_cut_reveal`, `ink_draw_reveal`, `whip_pan_in`, `zoom_through_in`).
  - **Intra-Video:** `>= 6` layouts Long-Form (`>= 4` Shorts), no back-to-back repeats; `>= 85%` unique BG plates (never consecutive); `<= 2` consecutive identical active motions.
  - **Host 3A Motif Rule:** Layers with `motif: true` (or `char_host3a_*`/`brand_*`) count as **1 shared entity** under the strictly **`< 10%`** shared-brand cap (`shared_brand_max_ratio: 0.10`), plus a separate limit of at most **`2`** repeats of the same `(pose_id, expression_id)` within any **`6`-scene window**.
  - **Inter-Video (`published_ledger.json`):** No back-to-back `hook_archetype`/`opening_fx`; no hook `> 30%` of last `10` videos; opening 30-word trigram overlap `<= 25%` vs. last `20`; `0%` cross-video hero reuse (exempting shared motifs); `>= 4`-episode Long-Form music cooldown.

### Automated QA Gates (`qa_report.json`, `R-18`..`R-24`)
- **QA-01 (`R-18`):** Codecs, CFR, `|nb_frames - total_frames| <= 1`, A/V sync `<= 1 fr` (FAIL `> 40 ms`), Start PTS `<= 22 ms` (FAIL `> 40 ms`), monotonic PTS.
- **QA-02 (`R-19`):** Long-Form `-14.0 ± 0.5 LUFS` (FAIL outside `[-15.0, -13.0]`), `TP <= -1.5 dBTP`; Shorts `-15.0 ± 0.5 LUFS` (FAIL outside `[-16.0, -14.0]`), `TP <= -2.0 dBTP`; LRA `3.0–12.0 LU` (FAIL outside `[2.0, 15.0]`).
- **QA-03 (`R-20`):** `-50 dB` silence: Shorts `0` gaps `>= 0.8 s`, edges `<= 0.4 s`; Long-Form `0` unannotated gaps `>= 2.5 s` (WARN `>= 1.5 s`).
- **QA-04 (`R-21`):** `0` unannotated black `>= 0.10 s` (`pic_th=0.98, pix_th=0.10`); `0` unannotated freezes `> 1.0 s` (`> 1.5 s` if `intentional_hold: true`) at `-60 dB`.
- **QA-05 (`R-22`):** `0 px²` overlap; 100% inside safe bounds; contrast `>= 7:1` (Shorts) / `>= 4.5:1` (`>= 3.0:1` large bold, Long-Form).
- **QA-06 (`R-12`, `R-13`, `R-23`):** Physics/horizon (`<= 0.02`)/facing pass; `render_report.json` audits `resolved_layer_presets` for zero `GROUNDED_STATIC` violations; BG covers canvas; props `>= 70%` in-frame; `halo_score <= 0.55` when interior `< 0.35`; corner alpha `<= 200`; cel IoU `>= 0.65`, shift `<= 8%`.
- **QA-07 (`R-24`):** `>= 1` non-empty scene-midpoint proof sheet JPEG.
- **QA-08 (`R-12.5`):** On maritime specs (`maritime_sandwich_3layer` or `"maritime"` tag), `resolved_layer_presets` requires `>= 1` active `FLUID_BUOYANT` layer (`ERR_QA08_MARITIME_NO_MOTION`) plus moving ship and `fg_waves` per sandwich scene (`ERR_QA08_SANDWICH_INCOMPLETE`).

### 5-Tier Failure Ladder & When-Unsure Defaults
`max_retries = 2` per stage: **Tier 0** publishes on 0 FAILs; **Tier 1** auto-repairs (`loudnorm`, quadrant shift, 1 px erode, tail trim) or throttles (`2x->1x`, `-preset fast -crf 20`); **Tier 2** (1 retry) downgrades only the failing scene (best cel + `2.0%/s` drift or base plate); **Tier 3** emits `fix_ticket.json` or flushes at `5.5 h` (`NEEDS_RETRY`); **Tier 4** quarantines and aborts CI non-zero.

Defaults when unsure: **TTS** = Gemini TTS (`Charon`, `1.00x`) for both Shorts and Long-Form; **missing ledger** = `[]`; **low-conf word (`< 0.5`)** = interpolate between `>= 0.7` neighbors; **no `>= 200 ms` pause in 4.5 s Short** = cut at punctuation or lowest-RMS `< -35 dBFS` in `3.2–4.0 s`; **uncertain motion/transition** = `"none"` + `hard_cut` (`+100 ms` J-cut / `-100 ms` SFX lead); **callout collision** = `top-right -> top-left -> center-top -> drop`; **LUFS vs. TP** = protect `TP` down to QA-02 LUFS floor; **freeze** = inject `2.0%/s` linear drift.

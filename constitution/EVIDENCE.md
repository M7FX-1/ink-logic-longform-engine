# Ink & Logic Constitution v2.2 — Evidence & Rationale Companion

**Version:** `2.2.0` | **Date:** 2026-12-13 | **Companion To:** `EDITING_ANIMATION_CONSTITUTION.md` (Rules) & `constitution_config.json` (Parameters)  
**Audit Trail:** Full 96-URL / 111-occurrence verification log in `constitution/sources_audit.md`.  
**Policy:** Every rule or threshold below is backed by either a **verified direct authoritative source** (`supports` or `partly supports` — zero Google Search redirect wrappers, zero Reddit/Quora/Scribd/Medium/Skillshare/SEO blogs) OR explicitly marked **`[heuristic]`** with concise engineering rationale and tuning guidance.

---

## 1. Delivery Profiles & Encoding (`export`, `QA-01`)

| Rule / Threshold | Basis | Verified Authoritative Source or `[heuristic]` Rationale & Tuning |
| :--- | :---: | :--- |
| Shorts hard max length `<= 180 s` (3 min) | `supports` | [YouTube Help: Three-Minute Shorts](https://support.google.com/youtube/answer/15424877?hl=en) confirms Shorts up to 3 minutes. |
| Shorts `15 s` floor, `72–88 s` target (`190–225` words); Long-Form `4:30–30:00` | `[heuristic]` | Balances Ink & Logic narrative arc depth against Shorts completion rate and Long-Form chapter pacing. Tune via `constitution_config.json` based on channel retention analytics. |
| `.mp4` (`+faststart`), H.264 High, `yuv420p`, BT.709, Closed GOP = half fps (`-g 15` @ 30fps / `-g 30` @ 60fps), `-bf 2`, 48 kHz AAC-LC stereo `384 kbps` | `supports` | [YouTube Recommended Upload Encoding Settings](https://support.google.com/youtube/answer/1722171?hl=en) specifies progressive H.264 High, 4:2:0, 2 consecutive B-frames, Closed GOP of half the frame rate, 48 kHz stereo audio at 384 kbps. |
| `libx264 -crf 18..20 -preset medium`, VBV `-maxrate 16M` (60fps) / `12M` (30fps) | `supports` / `[heuristic]` | [FFmpeg H.264 Encoding Guide](https://trac.ffmpeg.org/wiki/Encode/H.264) establishes CRF 17–18 as visually lossless (17–28 sane range). VBV caps (`12M`/`16M`) are `[heuristic]` peak-bitrate guardrails for clean line-art scenes (which naturally average 1.5–6 Mbps). Tune CRF ±1 if file size or banding shifts. |
| A/V sync `<= 1 fr` (`33.3 ms` @ 30fps / `16.7 ms` @ 60fps); hard FAIL `> 40 ms` | `supports` | [ITU-R BT.1359-1](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.1359-1-199811-I!!PDF-E.pdf) places subjective detectability at `+45 ms` to `-125 ms` and broadcast path tolerance at `+22.5 ms` to `-30 ms`. Enforcing `<= 1 fr` and hard-failing `> 40 ms` keeps Ink & Logic strictly inside detectability bounds. |

---

## 2. Audio-First Timeline, Forced Alignment & Single-Pass AAC (`R-03`, `R-14`, `R-16`)

| Rule / Threshold | Basis | Verified Authoritative Source or `[heuristic]` Rationale & Tuning |
| :--- | :---: | :--- |
| Rational frame timebase (`timeline.json` single source of truth) | `supports` | [OpenTimelineIO Timeline Structure](https://opentimelineio.readthedocs.io/en/latest/tutorials/otio-timeline-structure.html) establishes `RationalTime(value, rate)` as the standard representation to prevent floating-point frame drift. |
| WhisperX (`faster-whisper` + `wav2vec2` CTC) for Gemini Charon alignment | `supports` / `partly supports` | [Bain et al. (2023), WhisperX (INTERSPEECH 2023)](https://arxiv.org/abs/2303.00747) validates VAD + wav2vec2 forced phoneme alignment for accurate word timestamps. Comparative alignment benchmarks ([Rousso et al. 2024](https://arxiv.org/abs/2406.19363); [Zolkepli 2026](https://arxiv.org/abs/2610.17782)) show CTC/ASR aligners can still drift up to tens of milliseconds vs. MFA/human boundaries, which motivates our `-40 dBFS` RMS boundary snap (`[heuristic]`). |
| Never `-c copy` splice AAC; encode AAC-LC once in Stage 3 (`R-16`) | `supports` | [Apple Developer Documentation: AAC Encoding Background](https://developer.apple.com/documentation/quicktime-file-format/background_aac_encoding) documents **2,112 priming samples** (`44.0 ms` @ 48 kHz) prepended to every AAC bitstream. Splicing AAC chunks introduces audible 44 ms gaps/clicks; keeping 48 kHz PCM WAV through Stages 1–2 eliminates priming drift. |
| Zero-drift quantization (`round(t * fps)`), RMS `-40 dBFS` snap (`±40 ms`), `0.9 s` word cap, Start PTS `<= 22 ms` | `[heuristic]` | Prevents cumulative rounding error (`0 fr` drift), avoids clipping word tails during speech-to-silence transitions, and catches AAC priming leakage in `QA-01`. Tune RMS threshold (`-40 dBFS`) if mic/TTS noise floor changes. |

---

## 3. Editing, Pacing, Transitions & Snapping (`R-03`, `R-06`)

| Rule / Threshold | Basis | Verified Authoritative Source or `[heuristic]` Rationale & Tuning |
| :--- | :---: | :--- |
| **Minimum substantive scene length:** `1.0 s` (`30 fr` @ 30fps Shorts default; `60 fr` @ 60fps opt-in), `1.5 s` (`45 fr` @ 30fps Long-Form), `0.8 s` (`24 fr` @ 30fps default; `48 fr` @ 60fps opt-in) ONLY if `is_montage: true` on Shorts | `[heuristic]` | **Editorial comprehension rationale** *(N400 ERP claim removed in v2.2)*: Complex ink-and-watercolor diagrams and illustrated props require roughly a full second on mobile Shorts (and 1.5 s on dense 16:9 Long-Form plates) for a viewer to parse the subject, read a short callout, and register the narrative beat without visual fatigue. Tune upward (`1.2–2.0 s`) for dense maps/blueprints. |
| **Long-Form Intro (0–30 s):** tighter `2.5–4.5 s` cuts | `partly supports` / `[heuristic]` | [YouTube Help: Key Moments for Audience Retention](https://support.google.com/youtube/answer/9314415?hl=en&co=GENIE.Platform%3DDesktop) confirms YouTube explicitly measures the **first 30 seconds** as the Intro retention benchmark. The specific `2.5–4.5 s` cut range and `>= 50%` internal target are `[heuristic]`—tune from Studio retention dip graphs. |
| **Long-Form Chapters:** `4–6 min` chapter resets with mini-payoff + re-hook | `supports` | [Guo, Kim & Rubin (2014), ACM L@S](https://dl.acm.org/doi/10.1145/2556325.2566239) found median engagement with educational videos peaks at **~6 minutes** before dropping sharply. Structuring 4:30–30:00 episodes into 4–6 min chapters resets attention before that drop. |
| **Silent pause snapping:** hard cuts at `g_i >= 200 ms` | `supports` | [Campione & Véronis (2002), Speech Prosody](http://sprosig.org/sp2002/pdf/campione-veronis.pdf) analyzed ~6,000 multilingual pauses and categorized brief intra-clause gaps as `< 200 ms` vs. medium structural pauses at `200–1000 ms`. Cutting at `>= 200 ms` avoids slicing mid-phrase. |
| Shorts Hook (`1.0–1.5 s`), Shorts Body (`2.5–4.5 s`), Long-Form Body (`3.5–7.5 s`, cap `7.5 s`), Freeze Cap (`<= 1.0 s` / `1.5 s` hold), Anti-Metronome (`sigma >= 1.2 s` LF / `>= 0.6 s` Shorts) | `[heuristic]` | Prevents static-slideshow feel while giving illustrated history/science beats room to breathe. Tune `sigma` or mean shot length per script density in `constitution_config.json`. |
| Eye-Trace focal continuity across cuts | `[heuristic]` | Keeping the primary visual anchor near the outgoing region of interest reduces viewer re-acquisition effort on continuity cuts; intentionally break on narrative twists. |
| Zero preamble, active Frame 0, circular Shorts soft loop (`R-03` before alignment) | `[heuristic]` | Eliminates dead intro seconds in the Shorts feed and creates a seamless loop boundary quantized to exact `1/30 s` (`1,600` PCM samples @ 48 kHz default; `1/60 s` = `800` samples @ 60fps opt-in). |
| Hard-cut ratio (`>= 85–90%` LF, `>= 80–85%` Shorts, strict floor `>= 60%`), transition durations (`Whip Pan 200–333 ms`, `Cross-Dissolve 300–500 ms`, etc.), micro J-cuts (`+66..+150 ms` Shorts / `+150..+350 ms` LF), L-cuts (`250–600 ms`) | `[heuristic]` | Continuous-VO explainers desync under 1–2 s dialogue J/L-cuts; micro-offsets smooth hard cuts without detaching visuals from the active narrated word. Tune offsets in `constitution_config.json`. |
| Caption snapping to shot changes (within `500 ms`, never cross fade-to-black) | `partly supports` / `[heuristic]` | [Netflix Subtitle Timing Guidelines](https://partnerhelp.netflixstudios.com/hc/en-us/articles/360051554394-Timed-Text-Style-Guide-Subtitle-Timing-Guidelines) formalize shot-change alignment to prevent eye re-reading after cuts. The `500 ms` snap window is `[heuristic]` for fast Shorts pacing. |

---

## 4. Animation, Rigging, Lip Sync & Parallax (`R-07`, `R-08`, `R-09`, `R-10`, `R-11`, `R-12`, `R-27`)

| Rule / Threshold | Basis | Verified Authoritative Source or `[heuristic]` Rationale & Tuning |
| :--- | :---: | :--- |
| Effective DPS cadence translation (24 -> 30 / 60 fps) | `[heuristic]` (exact arithmetic) | Reusing raw 24fps frame holds plays `30/24 = 1.25x` too fast at 30fps and `60/24 = 2.5x` too fast at 60fps. Holding cels at `6–12 DPS` while panning cameras at native 30/60fps preserves hand-drawn feel without camera judder. |
| Zero-footskate walk sync (`R-09`) | `supports` / `[heuristic]` | [Yin (2007), UBC PhD Thesis](https://www.cs.ubc.ca/labs/imager/th/2007/YinPhdThesis/Yin_Kangkang.pdf) formalizes footskate and stance-foot contact constraints. The stepped-root / contact-pin equations (`dx = s * L_stride / N_cycle`) are exact kinematics; `anchor_norm = [0.5, 1.0]` is `[heuristic]`. |
| Cut-out rig hierarchy (`hip_pelvis -> torso_chest -> limbs/head`) | `supports` | [Godot Cutout Animation Docs](https://docs.godotengine.org/en/stable/tutorials/animation/cutout_animation.html) and [OpenToonz Cutout Animation Docs](https://opentoonz.readthedocs.io/en/latest/creating_cutout_animation.html) document hip-rooted parent-child hierarchies and joint pivot placement. Host 3A 3-part rig, joint-cap overlap (`15–25%`), and `±90°` / `±25°` CI tests are `[heuristic]`. |
| Rhubarb Lip Sync CLI (`-r pocketSphinx`, `--extendedShapes GHX`, `-f json`) | `supports` | [DanielSWolf/rhubarb-lip-sync](https://github.com/DanielSWolf/rhubarb-lip-sync) explicitly documents PocketSphinx default recognizer, 6 basic + `GHX` extended shapes, and JSON output. The `-33..-50 ms` anticipation shift and `< 2f / < 4f` viseme clamp are `[heuristic]`. |
| SVG Ink Draw-On (`stroke-dasharray` / `stroke-dashoffset` / `pathLength="100"`) | `supports` / `[heuristic]` | [MDN SVG `stroke-dasharray`](https://developer.mozilla.org/en-US/docs/Web/SVG/Reference/Attribute/stroke-dasharray) and [MDN SVG `pathLength`](https://developer.mozilla.org/en-US/docs/Web/SVG/Reference/Attribute/pathLength) verify normalized `pathLength="100"` dash animation. Specific durations (`0.3–0.8 s` arrows, `1.5–3.0 s` icons, `5.0–8.0 s` diagrams) are `[heuristic]`. |
| 2.5D Multiplane Parallax (`depth_z` stack, pinhole `p_i = f / (f + z_cam)`) | `partly supports` / `[heuristic]` | [Persee (2010), LS2N](https://pagesperso.ls2n.fr/~ricordel-v/papers/Persee2010-1.pdf) covers 2.5D depth representation and motion-parallax relative depth cues. The 5 canonical `depth_z` bands (`0.12`, `0.24`, `0.60`, `1.00`, `1.18`), `f = 1.2`, and `5%–22%` overscan margins are `[heuristic]`—tune `f` or overscan if camera pan amplitude increases. |
| Drawing budgets, 3-frame Frame-1-anchored line boil (`R-08`), diff-masked smears, Anticipation–Action–Settle, Ken Burns pan/zoom caps (`R-10`), `physics_class` & `facing_dir` locks (`R-12`, `R-27`) | `[heuristic]` | Engineered to prevent progressive line drift, pan judder on thin ink strokes, floating grounded objects, and backward vehicles. All bounds live in `constitution_config.json` and can be tuned per visual style. |

---

## 5. Assets, Alpha Hygiene & Decontamination (`R-13`, `R-23`)

| Rule / Threshold | Basis | Verified Authoritative Source or `[heuristic]` Rationale & Tuning |
| :--- | :---: | :--- |
| PNGs store straight (non-premultiplied) alpha | `supports` | [W3C PNG Specification Rationale §12.8](https://www.w3.org/TR/PNG-Rationale.html) explicitly mandates unassociated (non-premultiplied) alpha in PNG files, explaining why white-background cutouts bleed bright RGB into semi-transparent edge pixels during resizing unless premultiplied first. |
| MIT `rembg` segmentation with `alpha_matting=True` | `supports` | [danielgatis/rembg (GitHub)](https://github.com/danielgatis/rembg) confirms MIT license and `-a` / `alpha_matting` edge refinement. |
| Decontamination formula, premultiplied resize, CI Halo Gate (`halo_score > 0.55` when interior `< 0.35`), 3-Tier Missing-Asset Ladder, palette lock (`#F4EFE6` / `#1A1816`) | `[heuristic]` | Catches white matte fringes before rendering and enforces visual consistency across automated asset generation. Tune `halo_score` threshold (`0.55`) if switching to darker parchment backgrounds. |

---

## 6. Audio Mastering, Ducking, Music Licensing & Captions (`R-01`, `R-02`, `R-02b`, `R-04`, `R-05`)

| Rule / Threshold | Basis | Verified Authoritative Source or `[heuristic]` Rationale & Tuning |
| :--- | :---: | :--- |
| Loudness measurement (`LUFS`, `dBTP`, `LRA`) | `supports` / `partly supports` | [ITU-R BS.1770-5](https://www.itu.int/rec/R-REC-BS.1770) and [EBU R128](https://tech.ebu.ch/publications/r128/) define the integrated loudness (`LUFS`), true-peak (`dBTP`), and loudness range (`LRA`) algorithms implemented by FFmpeg `loudnorm` and `ebur128`. *(Note: EBU R128 targets `-23 LUFS` for broadcast; YouTube's `-14.0 LUFS` downward-only playback normalization is observed platform behavior, and Ink & Logic's `-14.0 / -15.0 LUFS`, `TP <= -1.5 / -2.0 dBTP`, and `LRA 3–12 LU` bounds are `[heuristic]` margins.)* |
| Two-pass linear `loudnorm`, `sidechaincompress` (`detection=rms`), `alimiter`, `amix=normalize=0`, `blackdetect`, `freezedetect` (`-60 dB`), `tile` | `supports` | [FFmpeg Filters Documentation](https://ffmpeg.org/ffmpeg-filters.html) directly verifies all filter options (`measured_I/LRA/TP`, `linear=true`, `detection=rms`, `-60 dB` freeze noise default, `tile`). |
| Music bed `>= 20 dB` below foreground narration (`-20` to `-26 dB` ducked) | `supports` | [W3C WCAG 2.2 SC 1.4.7: Low or No Background Audio (AAA)](https://www.w3.org/WAI/WCAG22/Understanding/low-or-no-background-audio.html) requires background sounds to be at least `20 dB` quieter than foreground speech. Specific EQ carve (`-3 dB @ 2500 Hz`), pre-attenuation (`-24 dB`), and compressor ratios are `[heuristic]`—calibrated empirically on real narration in `reproduction_report_v2.2.md`. |
| Audio Library ("Attribution not required") + CC0 allowlist; ban unverified Incompetech / `CC BY-NC` | `supports` | [YouTube Audio Library Help](https://support.google.com/youtube/answer/3376882?hl=en) confirms copyright-safe 'Attribution not required' tracks; [Creative Commons CC0 1.0 Deed](https://creativecommons.org/publicdomain/zero/1.0/deed.en) confirms public-domain waiver; [Incompetech Content ID Notice](https://incompetech.com/music/royalty-free/youtube-contentid.html) confirms tracks are pre-registered in Content ID and trigger claims if attribution is missed. |
| Caption & callout contrast (`>= 7:1` AAA Shorts; `>= 4.5:1` normal / `>= 3.0:1` large text AA Long-Form) | `supports` | [W3C WCAG 2.2 SC 1.4.3 Contrast (Minimum)](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum.html) verifies AA `4.5:1` / `3:1` (large >= 18pt / 14pt bold); [W3C WCAG 2.2 SC 1.4.6 Contrast (Enhanced)](https://www.w3.org/WAI/WCAG22/Understanding/contrast-enhanced.html) verifies AAA `7:1`. |
| Long-Form 16:9 Action Safe `93%` (`67 px` L/R, `38 px` T/B) & Title Safe `90%` (`96 px` L/R, `54 px` T/B) | `supports` | [SMPTE ST 2046-1 / RP 2046-2](https://smpte.io/doc/rp2046-2/) defines 93% Action Safe and 90% Title Safe apertures (pixel margins are exact percentages of `1920x1080`). |
| Long-Form `.srt`/`.vtt` rules (`<= 20 CPS`, `160–180 WPM`, max 2 lines, `<= 42 chars/line`, `0.833–7.0 s`) | `supports` | [Netflix English Timed Text Style Guide](https://partnerhelp.netflixstudios.com/hc/en-us/articles/217350977-English-Timed-Text-Style-Guide) verifies `<= 20 CPS`, max 2 lines, `<= 42 chars/line`, and `5/6 s (0.833 s)`–`7.0 s` bounds; [BBC Subtitle Guidelines](https://www.bbc.co.uk/accessibility/forproducts/guides/subtitles/) confirms `160–180 WPM`. |
| Shorts vertical safe zones (`title_safe_rect [49, 309, 888, 1540]`, `caption_rect [120, 1320, 860, 1460]`, ban `y = 1555`) | `partly supports` / `[heuristic]` | [Google Ads Help: Vertical Video Safe Zones](https://support.google.com/google-ads/answer/9128498?hl=en) confirms vertical Shorts overlays require safe zones. Exact organic pixel coordinates (`309 / 380 / 49 / 192 px`) and font auto-shrink (`68 -> 60 -> 54 px`, `<= 720 px`) are `[heuristic]`—re-verify if YouTube updates the mobile Shorts UI. |

---

## 7. Cloud CI (`ubuntu-24.04`), Remotion & Determinism (`R-15`, `R-16`, `R-17`, `R-25`)

| Rule / Threshold | Basis | Verified Authoritative Source or `[heuristic]` Rationale & Tuning |
| :--- | :---: | :--- |
| Public repo: `4 vCPU`, `16 GB RAM`, `14 GB` SSD, unlimited free minutes; Private repo: `2 vCPU`, `8 GB RAM` | `supports` | [GitHub-Hosted Runners Reference](https://docs.github.com/en/actions/reference/runners/github-hosted-runners) explicitly documents public vs. private standard Linux runner specs. |
| Private Free tier: `$12/mo` compute allowance, `500 MB` artifact storage, `10 GB` cache (7-day eviction) | `supports` | [GitHub Actions Billing Docs](https://docs.github.com/billing/managing-billing-for-github-actions/about-billing-for-github-actions) & [GitHub Changelog: Actions Cache Size (Nov 2025)](https://blog.github.com/changelog/2025-11-20-github-actions-cache-size-can-now-exceed-10-gb-per-repository/) verify `500 MB` artifacts, `$12` compute, and `10 GB` / 7-day default cache. |
| Hard caps: `6 h` job, `256` matrix jobs, `50` re-runs, `20` concurrent Free jobs, `retention-days: 1` | `supports` | [GitHub Actions Limits](https://docs.github.com/en/actions/reference/limits) & [Artifact Retention Docs](https://docs.github.com/en/organizations/managing-organization-settings/configuring-the-retention-period-for-github-actions-artifacts-and-logs-in-your-organization) directly verify every cap. |
| Pin `runs-on: ubuntu-24.04` (avoid `ubuntu-latest` 26.04 migration) & run `free-disk-space` | `partly supports` | [Free Disk Space Action (GitHub Marketplace)](https://github.com/marketplace/actions/free-disk-space-ubuntu-runners) confirms the Oct–Nov 2026 `ubuntu-latest` migration to `26.04` and package cleanup; exact GB reclaimed (`~25–31 GB`) varies by image (`[heuristic]`). |
| Remotion 4.0 license (`<= 3` free; `4+` Company License `$100/mo` min / `$0.01/render`) & `--gl=swangle` on GPU-less CI | `supports` | [Remotion License & Pricing](https://www.remotion.dev/docs/license/pricing) (updated Dec 11, 2026) and [Remotion `--gl` Options](https://www.remotion.dev/docs/gl-options) directly verify license thresholds, `--gl=swangle` on GPU-less runners, and `--gl=angle` memory-leak/CI failure issues. |
| Deterministic RNG seeding, Python pixel determinism, and FFmpeg structural determinism without `-threads 1` | `[heuristic]` | Ensures reproducible chunk caching and QA without sacrificing multi-core FFmpeg speed (`arXiv:2605.16376` removed in v2.2 as unrelated). |

---

## 8. Platform Policy, Disclosure, Copyright & QA Gates (`R-18`..`R-26`)

| Rule / Threshold | Basis | Verified Authoritative Source or `[heuristic]` Rationale & Tuning |
| :--- | :---: | :--- |
| YouTube July 15, 2025 "Inauthentic Content" update (AI storytelling allowed; mass-produced slideshows / superficially varied stories demonetized) | `supports` | [TeamYouTube YPP Policy FAQ (July 2025)](https://support.google.com/youtube/thread/356734251/response-to-creator-questions-about-ypp-policies-july-2025?hl=en) & [YouTube Channel Monetization Policies](https://support.google.com/youtube/answer/1311392?hl=en) confirm AI storytelling remains eligible while repetitive/mass-produced templates are ineligible. |
| GenAI Disclosure & Likeness (`AI use = No` for stylized 2D ink-and-watercolor with zero realistic fake footage/voices; `Yes` otherwise) | `supports` | [YouTube Help: Disclosing GenAI Content](https://support.google.com/youtube/answer/14328491?hl=en&co=GENIE.Platform%3DDesktop) & [YouTube Privacy Guidelines](https://support.google.com/youtube/answer/2801895?hl=en) confirm non-realistic animation is exempt while realistic synthetic events/likenesses require disclosure and face privacy removal. |
| 1–3 min Shorts global block on any Content ID claim; 3 copyright strikes in 90 days terminate account | `supports` | [YouTube Help: Music Eligibility for Shorts](https://support.google.com/youtube/answer/13486873?hl=en) & [YouTube Help: Copyright Strikes](https://support.google.com/youtube/answer/2814000?hl=en) directly verify both enforcement rules. |
| Raw AI prompts lack copyright; anchor authorship in human scripts, compositing, and choreography | `supports` | [U.S. Copyright Office, Copyright & AI Part 2: Copyrightability (Jan 2025)](https://www.copyright.gov/ai/Copyright-and-Artificial-Intelligence-Part-2-Copyrightability-Report.pdf) concludes prompts alone do not establish human authorship, whereas human creative selection, arrangement, and modification are protectable. |
| Mechanical Anti-Repetition (`R-26`: `>= 6`/`>= 4` archetypes, `>= 85%` unique plates, `<= 25%` opening trigram overlap, `0%` cross-video hero reuse, `>= 4`-ep music cooldown), YMYL firewall, QA-03/04/05/06/07 thresholds & 5-Tier Failure Ladder | `[heuristic]` | Proactive operational guardrails designed to keep Ink & Logic safely away from YouTube's "inauthentic content" boundary and catch broken renders automatically. Tune thresholds in `constitution_config.json`. |

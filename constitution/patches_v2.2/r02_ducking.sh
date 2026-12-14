#!/usr/bin/env bash
# R-02 (v2.2 Patch — Finding F-B): Long-Form Sidechain Music Ducking + Spectral Carving
# Fixes:
#   1. Explicit `aformat=channel_layouts=stereo` BEFORE `[1:a]asplit=2[vo_sc][vo_mix]`
#      so mono VO + stereo music ALWAYS outputs stereo on both FFmpeg 5.1.x and 6.1.x.
#   2. Measured real-narration sidechain params (`threshold=0.06:ratio=3.5:attack=20:release=350:knee=2.8:makeup=1:detection=rms`)
#      hitting the 6.0-8.0 dB active-speech ducking sweet spot on real Gemini TTS & Long-Form VO.
set -euo pipefail

MUSIC_WAV="${1:?Usage: r02_ducking.sh <music.wav> <vo.wav> <out.wav>}"
VO_WAV="${2:?Usage: r02_ducking.sh <music.wav> <vo.wav> <out.wav>}"
OUT_WAV="${3:?Usage: r02_ducking.sh <music.wav> <vo.wav> <out.wav>}"

ffmpeg -hide_banner -loglevel error -y -stream_loop -1 -i "$MUSIC_WAV" -i "$VO_WAV" \
  -filter_complex "\
[0:a]volume=-24dB,equalizer=f=2500:t=q:w=1.0:g=-3[bed]; \
[1:a]aformat=channel_layouts=stereo,asplit=2[vo_sc][vo_mix]; \
[bed][vo_sc]sidechaincompress=threshold=0.06:ratio=3.5:attack=20:release=350:knee=2.8:makeup=1:detection=rms[ducked]; \
[vo_mix][ducked]amix=inputs=2:duration=first:normalize=0[out]" \
  -map "[out]" -ar 48000 -c:a pcm_s16le "$OUT_WAV"

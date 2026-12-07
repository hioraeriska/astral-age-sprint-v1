# Astral Age Sprint — One Minute of Star Magic

[![Astral Age Sprint](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![Rank](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/hioraeriska/astral-age-sprint-v1/rank.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![Reward](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/hioraeriska/astral-age-sprint-v1/reward.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)

A 60-second vertical pilot for an 80s New Age space magic fantasy series,
made end to end by this entry's own program. Eight distinct scenes follow
one hooded traveller — indigo robe, gold trim, amber eyes, crescent staff —
from a violet nebula horizon to a close-up facing the first light, with gold
serif scene titles and a synthesised synth-pad score.

## What is in this repository

- `video.mp4` — the video: 60.000 s, 1080x1920, H.264 + AAC, made by
  `generate_video.py`.
- `keyframes.jpg` — the sheet the judge sees: 8 stills from the video at
  equal spacing, made with the exact ffmpeg commands from the kit RULES.txt
  (1004x886).
- `generate_video.py` — the program that made the video (numpy + PIL,
  fixed seed, deterministic): it renders 1440 frames, synthesises the audio
  (Fmaj7 → Gadd9 → Am7 → Cmaj9 pads, sparkle motif, sub-bass, peak
  −6 dBFS), and muxes them with ffmpeg.
- `main.py` — the entrypoint make.fun runs (standard library only): it
  copies `keyframes.jpg` to `/output/entry.png` and prints that path.
- `LICENSE` — MIT.

## How to re-run it

```sh
python3 generate_video.py   # renders frames, audio, video.mp4, keyframes.jpg
```

Running it twice produces a byte-identical `video.mp4` (fixed seed,
single-threaded ffmpeg). The frames land in `/tmp/astral-frames` and the
keyframe stills in `/tmp/astral-stills`; neither is committed.

See the bounty on [make.fun](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c).

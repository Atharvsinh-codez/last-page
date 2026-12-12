# The Last Page — Astra 6.3

Made by [@athrix_codes](https://x.com/@athrix_codes) · Prompt by [@chetaslua](https://x.com/chetaslua) · Made with CapyAI

A small fox wakes a sleeping library. A 60-second animated short, rendered at 2048 × 1152, 24 fps, with original stereo sound.

[Download the full-quality MP4](https://github.com/Atharvsinh-codez/last-page/raw/refs/heads/main/astra-6.3-the-last-page.mp4) · [Download the offline HTML player](https://github.com/Atharvsinh-codez/last-page/raw/refs/heads/main/the-last-page.html) · [Prompt and credits](prompt.md)

Open the downloaded HTML in a browser and press Play. The film and soundtrack are embedded, so no server or internet connection is needed.

![Still frames from all nine shots](audit/film.jpg)

## Render locally

Use Python 3 with FFmpeg and ffprobe on your PATH. The artwork and music are generated in Python. FFmpeg encodes the video and audio.

```sh
python -m pip install numpy opencv-python pycairo scipy Pillow
python paint_scene.py
```

With no arguments, `paint_scene.py` renders the reading hall and three 600 × 450 crops in `audit/`. To rebuild the movie, run the following from the repository root. These commands overwrite the generated soundtrack, numbered reels, web MP4, and HTML player.

```sh
python score.py
python paint_scene.py 1 2 3 4 5 6 7 8 9
python assemble.py
```

The standalone MP4 uses a higher-bitrate version of the page burst and 320 kbps stereo audio. The HTML player embeds the smaller [web edit](reels/the-last-page.mp4).

`python verify.py` checks the embedded video, samples frames from each shot, and tests offline playback in Google Chrome. This step also requires `python -m pip install playwright` and Chrome installed locally.

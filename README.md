# ✨ Air Draw Magic

Draw glowing, sparkly magic **in thin air** with just your index finger. No special hardware, only a webcam and Python.

> 🎥 Demo video: _add your LinkedIn post link here_

## Features
- Real-time hand tracking with **MediaPipe Hands**
- Magical glowing strokes with colours that shift as you draw
- Sparkles and little star glints follow your fingertip
- Gesture controls: draw, pause, small eraser, full magic erase
- **Magic erase:** close your fist and your drawing dissolves into swirling fairy dust
- Smooth, jitter-free lines (adaptive smoothing)
- Built-in recorder (saves `.mp4`) and screenshot key

## Installation
Python **3.12** is recommended (MediaPipe may not support newer versions yet).

```bash
git clone https://github.com/<your-username>/air-draw-neon.git
cd air-draw-neon
pip install -r requirements.txt
python air_draw.py
```

## Gestures
| Gesture | Action |
|---|---|
| Index finger up (others folded) | Draw |
| Open palm | Pause (pen lifted) |
| Pinch: thumb + index, other fingers open | Small eraser |
| Fist (hold ~0.2 s) | Magic erase everything |

## Keys
| Key | Action |
|---|---|
| `m` / `1`-`5` | Magic colours / solid colours |
| `[` `]` | Darker / brighter camera background |
| `c` | Magic erase everything |
| `s` | Save a picture |
| `r` | Start / stop recording |
| `h` | Show / hide help |
| `q` / `Esc` | Quit |

## How it works
1. **OpenCV** captures webcam frames (mirrored for a natural feel).
2. **MediaPipe Hands** returns 21 landmarks per hand. Fingertip vs. joint distances from the wrist decide which fingers are open, which gives the gestures.
3. Gestures must stay stable for a few frames before they trigger. This avoids accidental erases.
4. The index fingertip is smoothed (slow movement = more smoothing, fast movement = more responsive) and drawn as a layered line on a separate ink layer.
5. A particle system (NumPy arrays) creates the sparkles, with twinkle and star glints.
6. Magic erase sweeps a circular wave from the fist. Every ink pixel it touches becomes a swirling dust particle.
7. The glow comes from blurring the ink and sparkle layers at lower resolution and adding them back on top of the camera frame.

## Tech stack
Python · OpenCV · MediaPipe · NumPy
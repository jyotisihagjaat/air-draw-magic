"""
AIR DRAW MAGIC
Draw glowing, sparkly magic in the air with your index finger. Webcam + Python only.

Install (Python 3.12):
    pip install opencv-python mediapipe==0.10.14 numpy

Run:
    python air_draw.py

HAND GESTURES
    Index finger up (other fingers folded) ... DRAW with sparkles
    Open palm ................................ PAUSE (pen lifted, stop writing)
    Pinch (thumb + index, other 3 fingers open) ... small ERASER (erases a little)
    Fist (close your hand) ................... MAGIC ERASE (erases everything)

KEYS
    m = magic rainbow colours     1-5 = solid colours
    [ ] = darker / brighter camera background
    c = magic erase everything    s = save a picture
    r = start / stop recording    h = show / hide help
    q or Esc = quit
"""
import os
import sys
import time

import cv2
import numpy as np
import mediapipe as mp

W, H = 1280, 720          # output size
CAM_INDEX = 0             # change to 1 if the wrong camera opens
REC_FPS = 30
ERASER_R = 55             # size of the pinch eraser
WIN = "Air Draw Magic"
FONT = cv2.FONT_HERSHEY_SIMPLEX

rng = np.random.default_rng()
K3 = np.ones((3, 3), np.uint8)

# sparkle colours (BGR): white, gold, pink, icy cyan, lavender
PALETTE = np.array([
    (255, 255, 255),
    (120, 215, 255),
    (203, 150, 255),
    (255, 235, 150),
    (255, 170, 215),
], np.float32)

SOLID = {
    ord("1"): (255, 200, 90),    # icy blue
    ord("2"): (203, 120, 255),   # pink
    ord("3"): (160, 255, 170),   # mint
    ord("4"): (90, 210, 255),    # gold
    ord("5"): (255, 255, 255),   # white
}

NEED = {"DRAW": 2, "PINCH": 2, "PALM": 2, "FIST": 6, "NONE": 4}  # frames to confirm a gesture


def ip(p):
    return int(p[0]), int(p[1])


# ----------------------------------------------------------------- sparkles
class Particles:
    FIELDS = ("pos", "vel", "life", "maxlife", "col", "grav", "phase", "glint")

    def __init__(self, cap=3500):
        self.cap = cap
        self.pos = np.zeros((0, 2), np.float32)
        self.vel = np.zeros((0, 2), np.float32)
        self.life = np.zeros(0, np.float32)
        self.maxlife = np.zeros(0, np.float32)
        self.col = np.zeros((0, 3), np.float32)
        self.grav = np.zeros(0, np.float32)
        self.phase = np.zeros(0, np.float32)
        self.glint = np.zeros(0, bool)

    def add(self, pos, vel, life, col, grav, glint):
        n = len(pos)
        if n == 0:
            return
        life = np.asarray(life, np.float32)
        grav = np.broadcast_to(np.asarray(grav, np.float32), (n,))
        new = (np.asarray(pos, np.float32), np.asarray(vel, np.float32), life, life.copy(),
               np.asarray(col, np.float32), grav.astype(np.float32),
               rng.uniform(0, 6.28, n).astype(np.float32), np.asarray(glint, bool))
        for name, arr in zip(self.FIELDS, new):
            setattr(self, name, np.concatenate([getattr(self, name), arr])[-self.cap:])

    def update(self):
        if len(self.life) == 0:
            return
        self.vel *= 0.96
        self.vel[:, 1] += self.grav
        self.pos += self.vel
        self.life -= 1
        keep = self.life > 0
        if not keep.all():
            for name in self.FIELDS:
                setattr(self, name, getattr(self, name)[keep])

    def render(self, fx, t):
        if len(self.life) == 0:
            return
        fade = np.clip(self.life / self.maxlife * 1.6, 0, 1)
        br = fade * (0.65 + 0.35 * np.sin(self.phase + t * 0.7))
        xs = self.pos[:, 0].astype(np.int32)
        ys = self.pos[:, 1].astype(np.int32)
        ok = (xs > 2) & (xs < W - 3) & (ys > 2) & (ys < H - 3)
        if not ok.any():
            return
        fx[ys[ok], xs[ok]] = np.minimum(255, self.col[ok] * br[ok, None]).astype(np.uint8)
        fx[:] = cv2.dilate(fx, K3)
        # little 4-point star glints on the brightest sparkles
        for i in np.nonzero(ok & self.glint & (br > 0.5))[0][:40]:
            x, y = int(xs[i]), int(ys[i])
            L = 3 + int(5 * br[i])
            c = tuple(int(v) for v in np.minimum(255, self.col[i] * 0.5 + 140 * br[i]))
            cv2.line(fx, (x - L, y), (x + L, y), c, 1, cv2.LINE_AA)
            cv2.line(fx, (x, y - L), (x, y + L), c, 1, cv2.LINE_AA)


def pick_colors(n, base=None):
    cols = PALETTE[rng.integers(0, len(PALETTE), n)].copy()
    if base is not None:
        m = rng.random(n) < 0.5
        cols[m] = np.minimum(255, np.array(base, np.float32) * 0.6 + 110)
    return cols


def sparkle_trail(parts, pt, base, n):
    pos = np.array(pt, np.float32) + rng.normal(0, 3.5, (n, 2))
    ang = rng.uniform(0, 6.283, n)
    sp = rng.uniform(0.2, 1.8, n)
    vel = np.stack([np.cos(ang) * sp, np.sin(ang) * sp - 0.15], 1)
    parts.add(pos, vel, rng.uniform(22, 55, n), pick_colors(n, base),
              rng.uniform(0.0, 0.05, n), rng.random(n) < 0.3)


def burst(parts, c, n=160):
    ang = rng.uniform(0, 6.283, n)
    sp = rng.uniform(1.0, 6.5, n)
    vel = np.stack([np.cos(ang) * sp, np.sin(ang) * sp], 1)
    pos = np.tile(np.array(c, np.float32), (n, 1))
    parts.add(pos, vel, rng.uniform(30, 70, n), pick_colors(n),
              rng.uniform(-0.03, 0.02, n), rng.random(n) < 0.4)


def dust_from_pixels(parts, ys, xs, ink, center, power=1.0):
    """Turn erased ink pixels into swirling fairy dust."""
    n = len(xs)
    if n == 0:
        return
    pos = np.stack([xs, ys], 1).astype(np.float32)
    d = pos - np.array(center, np.float32)
    dist = np.linalg.norm(d, axis=1, keepdims=True) + 1e-3
    radial = d / dist
    tang = np.stack([-radial[:, 1], radial[:, 0]], 1)
    vel = (radial * rng.uniform(0.8, 4.5, (n, 1)) + tang * rng.uniform(0.3, 2.2, (n, 1))) * power
    vel = vel + rng.normal(0, 0.6, (n, 2)) + np.array([0, -0.7])
    tint = PALETTE[rng.integers(0, len(PALETTE), n)]
    col = np.minimum(255, ink[ys, xs].astype(np.float32) * 0.4 + tint * 0.7)   # pastel, colourful dust
    parts.add(pos, vel, rng.uniform(35, 85, n), col, rng.uniform(-0.04, 0.02, n), rng.random(n) < 0.3)


# ----------------------------------------------------------------- helpers
def classify(p):
    hs = np.linalg.norm(p[0] - p[9]) + 1e-6

    def ext(tip, pip):
        return np.linalg.norm(p[tip] - p[0]) > np.linalg.norm(p[pip] - p[0]) * 1.1

    idx, mid, ring, pnk = ext(8, 6), ext(12, 10), ext(16, 14), ext(20, 18)
    pinch = np.linalg.norm(p[4] - p[8]) < 0.30 * hs
    if pinch and (mid or ring or pnk):
        return "PINCH"
    if idx and mid and ring and pnk:
        return "PALM"
    if idx and not (mid or ring or pnk):
        return "DRAW"
    if not (idx or mid or ring or pnk):
        return "FIST"
    return "NONE"


def smooth_pt(old, target):
    target = np.asarray(target, np.float32)
    if old is None:
        return target
    d = float(np.linalg.norm(target - old))
    a = float(np.clip(0.30 + d / 70.0, 0.30, 0.90))   # slow = smooth, fast = responsive
    return old + (target - old) * a


def magic_color(phase):
    h = int(125 + 40 * np.sin(phase))                 # cyan -> blue -> violet -> pink
    return tuple(int(v) for v in cv2.cvtColor(np.uint8([[[h, 140, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])


def draw_segment(ink, p0, p1, col):
    seg = np.zeros_like(ink)
    c = np.array(col, np.float32)
    cv2.line(seg, p0, p1, tuple(int(v * 0.35) for v in c), 13, cv2.LINE_AA)
    cv2.line(seg, p0, p1, tuple(int(v * 0.85) for v in c), 7, cv2.LINE_AA)
    cv2.line(seg, p0, p1, (255, 255, 255), 3, cv2.LINE_AA)
    np.maximum(ink, seg, out=ink)


def start_wave(wv, parts, c):
    wv["on"], wv["c"], wv["r"], wv["flash"] = True, c, 0.0, 1.0
    wv["max"] = max(np.hypot(c[0] - x, c[1] - y) for x in (0, W) for y in (0, H)) + 20
    burst(parts, c, 160)


def open_camera():
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        print("Camera could not be opened. Close other apps using the camera, or change CAM_INDEX.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    return cap


HELP = [
    "Index finger up  = draw",
    "Open palm        = pause",
    "Pinch (OK sign)  = small eraser",
    "Fist             = magic erase all",
    "m / 1-5 colours | [ ] background | s save | r record | q quit",
]


# ----------------------------------------------------------------- main
def main():
    cap = open_camera()
    hands = mp.solutions.hands.Hands(max_num_hands=1, model_complexity=1,
                                     min_detection_confidence=0.6, min_tracking_confidence=0.6)
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1100, 619)

    ink = np.zeros((H, W, 3), np.uint8)
    parts = Particles()
    wv = {"on": False, "c": (W // 2, H // 2), "r": 0.0, "max": 1.0, "flash": 0.0}
    solid, phase, bg_level = None, 0.0, 0.8
    gesture, cand, cand_n = "NONE", "NONE", 0
    smooth = None
    help_on, t = True, 0
    writer, rec_t0, rec_n = None, 0.0, 0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("No frame from camera.")
            break
        frame = cv2.flip(frame, 1)
        if frame.shape[1] != W or frame.shape[0] != H:
            frame = cv2.resize(frame, (W, H))
        t += 1
        if t == 360:
            help_on = False

        # ---- hand + gesture
        res = hands.process(cv2.cvtColor(cv2.resize(frame, (640, 360)), cv2.COLOR_BGR2RGB))
        pts, raw = None, "NONE"
        if res.multi_hand_landmarks:
            pts = np.array([(l.x * W, l.y * H) for l in res.multi_hand_landmarks[0].landmark], np.float32)
            raw = classify(pts)
        if raw == cand:
            cand_n += 1
        else:
            cand, cand_n = raw, 1
        entered = False
        if cand != gesture and cand_n >= NEED[cand]:
            gesture, entered = cand, True
            smooth = None
        if pts is None:
            smooth = None

        # ---- actions
        cursor = None
        if pts is not None:
            if gesture == "DRAW":
                new = smooth_pt(smooth, pts[8])
                if smooth is not None:
                    d = float(np.linalg.norm(new - smooth))
                    if solid is None:
                        phase += d * 0.012
                    col = solid or magic_color(phase)
                    draw_segment(ink, ip(smooth), ip(new), col)
                    sparkle_trail(parts, new, col, 2 + min(7, int(d / 5)))
                else:
                    col = solid or magic_color(phase)
                smooth = new
                cursor = ("draw", new, col)
            elif gesture == "PINCH":
                new = smooth_pt(smooth, (pts[4] + pts[8]) / 2)
                smooth = new
                cx, cy = ip(new)
                R = ERASER_R
                x0, x1, y0, y1 = max(0, cx - R), min(W, cx + R + 1), max(0, cy - R), min(H, cy + R + 1)
                if x1 > x0 and y1 > y0:
                    roi = ink[y0:y1, x0:x1]
                    yy, xx = np.ogrid[y0:y1, x0:x1]
                    m = (xx - cx) ** 2 + (yy - cy) ** 2 <= R * R
                    ys, xs = np.nonzero(m & (roi.max(axis=2) > 40))
                    if len(xs):
                        sel = rng.choice(len(xs), min(len(xs), 25), replace=False)
                        dust_from_pixels(parts, ys[sel] + y0, xs[sel] + x0, ink, (cx, cy), 0.5)
                        roi[m] = 0
                cursor = ("erase", new, None)
            elif gesture == "FIST" and entered:
                start_wave(wv, parts, ip(pts[9]))

        # ---- magic erase wave: sweeps outwards, turning the drawing into fairy dust
        if wv["on"]:
            r_old, r_new, c = wv["r"], wv["r"] + 58, wv["c"]
            ring_mask = np.zeros((H, W), np.uint8)
            cv2.circle(ring_mask, c, int(r_new), 255, -1)
            if r_old > 0:
                cv2.circle(ring_mask, c, int(r_old), 0, -1)
            area = ring_mask > 0
            ys, xs = np.nonzero(area & (ink.max(axis=2) > 40))
            if len(xs):
                sel = rng.choice(len(xs), min(len(xs), 260), replace=False)
                dust_from_pixels(parts, ys[sel], xs[sel], ink, c, 1.0)
            ink[area] = 0
            wv["r"] = r_new
            if r_new > wv["max"]:
                wv["on"] = False

        # ---- effects layer
        parts.update()
        fx = np.zeros((H, W, 3), np.uint8)
        parts.render(fx, t)
        if wv["on"]:
            k = max(0.0, 1 - wv["r"] / wv["max"])
            r = int(wv["r"])
            cv2.circle(fx, wv["c"], r, tuple(int(v * k) for v in (255, 210, 255)), 3, cv2.LINE_AA)
            if r > 45:
                cv2.circle(fx, wv["c"], r - 45, tuple(int(v * k * 0.7) for v in (255, 235, 150)), 2, cv2.LINE_AA)
            if r > 90:
                cv2.circle(fx, wv["c"], r - 90, tuple(int(v * k * 0.5) for v in (120, 215, 255)), 1, cv2.LINE_AA)
        bloom = None                                  # soft flash, only shows through the glow
        if wv["flash"] > 0.02:
            bloom = np.zeros((H, W, 3), np.uint8)
            rad = int(30 + 60 * (1 - wv["flash"]))
            cv2.circle(bloom, wv["c"], rad, tuple(int(v * wv["flash"]) for v in (255, 235, 255)), -1, cv2.LINE_AA)
            wv["flash"] *= 0.82
        if cursor is not None:
            p = ip(cursor[1])
            if cursor[0] == "draw":
                cv2.circle(fx, p, 11, tuple(int(v * 0.7) for v in cursor[2]), 2, cv2.LINE_AA)
            else:
                cv2.circle(fx, p, ERASER_R, (200, 190, 235), 2, cv2.LINE_AA)
            cv2.circle(fx, p, 4, (255, 255, 255), -1, cv2.LINE_AA)

        # ---- compose: camera + ink + sparkles + soft neon glow
        src = cv2.add(ink, fx)
        glow_src = src if bloom is None else cv2.add(src, bloom)
        half = cv2.resize(glow_src, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        quarter = cv2.resize(half, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        g1 = cv2.resize(cv2.GaussianBlur(half, (0, 0), 3), (W, H))
        g2 = cv2.resize(cv2.GaussianBlur(quarter, (0, 0), 4), (W, H))
        neon = cv2.add(src, cv2.add(g1, cv2.convertScaleAbs(g2, alpha=1.5)))
        out = cv2.add(cv2.convertScaleAbs(frame, alpha=bg_level), neon)

        if writer is not None:                      # record at real-time speed
            target = int((time.time() - rec_t0) * REC_FPS) + 1
            while rec_n < target:
                writer.write(out)
                rec_n += 1

        view = out.copy()
        label = {"DRAW": "Drawing", "PINCH": "Eraser", "PALM": "Paused",
                 "FIST": "Magic erase", "NONE": "Show your hand"}[gesture if pts is not None else "NONE"]
        cv2.putText(view, label, (24, H - 24), FONT, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
        if writer is not None:
            cv2.circle(view, (W - 34, 34), 9, (0, 0, 255), -1, cv2.LINE_AA)
        if help_on:
            for i, line in enumerate(HELP):
                cv2.putText(view, line, (24, 40 + i * 30), FONT, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WIN, view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
        elif key == ord("c"):
            start_wave(wv, parts, (W // 2, H // 2))
        elif key == ord("m"):
            solid = None
        elif key in SOLID:
            solid = SOLID[key]
        elif key == ord("["):
            bg_level = max(0.15, bg_level - 0.05)
        elif key == ord("]"):
            bg_level = min(1.0, bg_level + 0.05)
        elif key == ord("h"):
            help_on = not help_on
        elif key == ord("s"):
            name = time.strftime("air_draw_%Y%m%d_%H%M%S.png")
            cv2.imwrite(name, out)
            print("Saved", name)
        elif key == ord("r"):
            if writer is None:
                name = time.strftime("air_draw_%Y%m%d_%H%M%S.mp4")
                writer = cv2.VideoWriter(name, cv2.VideoWriter_fourcc(*"mp4v"), REC_FPS, (W, H))
                rec_t0, rec_n = time.time(), 0
                print("Recording ->", name)
            else:
                writer.release()
                writer = None
                print("Recording saved")

    if writer is not None:
        writer.release()
    cap.release()
    hands.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
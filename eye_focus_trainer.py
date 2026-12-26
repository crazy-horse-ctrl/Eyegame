"""
Eye-Tracking Focus Trainer
==========================
A desktop attention-training game that uses your webcam to estimate where you
are looking on screen. Built for ADHD-style sustained-attention practice:
hold your gaze on a target while distractors try to pull you away.

Runs as a standalone desktop app (pygame window). No internet required.

Controls
--------
ENTER / SPACE : select
C             : recalibrate
M             : toggle mouse mode (test without a camera)
ESC           : back / quit

Sessions are saved to:  ~/EyeFocusTrainer/sessions.csv
"""

import csv
import math
import os
import random
import sys
import threading
import time
from collections import deque
from datetime import datetime

import numpy as np
import pygame

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------

APP_NAME = "Eye-Tracking Focus Trainer"
DATA_DIR = os.path.join(os.path.expanduser("~"), "EyeFocusTrainer")
SESSION_FILE = os.path.join(DATA_DIR, "sessions.csv")
CALIB_FILE = os.path.join(DATA_DIR, "calibration.npz")

ROUND_SECONDS = 60
TARGET_RADIUS = 70
DISTRACTOR_RADIUS = 46
DWELL_TO_DISTRACT = 0.35      # seconds of gaze on a distractor = distraction
TARGET_MOVE_MIN = 3.5
TARGET_MOVE_MAX = 6.5
SMOOTHING = 0.35              # 0 = no smoothing, 0.9 = very sluggish

# Colours
BG = (14, 16, 24)
FG = (232, 236, 245)
MUTED = (120, 130, 150)
ACCENT = (86, 204, 242)
GOOD = (108, 219, 150)
WARN = (247, 184, 92)
BAD = (240, 106, 106)

# MediaPipe FaceMesh landmark indices (refine_landmarks=True)
RIGHT_IRIS = [469, 470, 471, 472]   # user's right eye
LEFT_IRIS = [474, 475, 476, 477]    # user's left eye
RIGHT_CORNERS = (33, 133)
LEFT_CORNERS = (362, 263)
RIGHT_LIDS = (159, 145)
LEFT_LIDS = (386, 374)


# ----------------------------------------------------------------------------
# Threaded camera reader (keeps the UI at full frame rate)
# ----------------------------------------------------------------------------

class Camera:
    """Opens the first webcam that actually delivers frames.

    Windows machines often expose several phantom capture devices (virtual
    cams, IR sensors), so we probe a few indices with a few backends rather
    than assuming index 0 works.
    """

    def __init__(self, width=640, height=480):
        import cv2
        self.cv2 = cv2
        self.frame = None
        self.ok = False
        self.error = ""
        self.info = ""
        self._lock = threading.Lock()
        self._running = False
        self.cap = None

        if sys.platform.startswith("win"):
            backends = [(cv2.CAP_DSHOW, "DirectShow"), (cv2.CAP_MSMF, "MediaFoundation"),
                        (cv2.CAP_ANY, "auto")]
        else:
            backends = [(cv2.CAP_ANY, "auto")]

        tried = []
        for index in range(4):
            for flag, name in backends:
                cap = None
                try:
                    cap = cv2.VideoCapture(index, flag)
                    if not cap.isOpened():
                        tried.append(f"cam{index}/{name}: not opened")
                        cap.release()
                        continue
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                    ok, frame = cap.read()
                    # some drivers need a moment before the first good frame
                    if not ok or frame is None:
                        time.sleep(0.4)
                        ok, frame = cap.read()
                    if ok and frame is not None:
                        self.cap = cap
                        self.ok = True
                        self.info = f"camera {index} via {name}"
                        break
                    tried.append(f"cam{index}/{name}: opened but no frames")
                    cap.release()
                except Exception as e:
                    tried.append(f"cam{index}/{name}: {e}")
                    if cap is not None:
                        try:
                            cap.release()
                        except Exception:
                            pass
            if self.ok:
                break

        if not self.ok:
            self.error = ("No working webcam. Tried: " + "; ".join(tried[:6])
                          if tried else "No webcam detected.")
            return

        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ok, frame = self.cap.read()
            if ok:
                frame = self.cv2.flip(frame, 1)  # mirror
                with self._lock:
                    self.frame = frame
            else:
                time.sleep(0.01)

    def read(self):
        with self._lock:
            return None if self.frame is None else self.frame.copy()

    def release(self):
        self._running = False
        try:
            self.cap.release()
        except Exception:
            pass


# ----------------------------------------------------------------------------
# Gaze feature extraction
# ----------------------------------------------------------------------------

class HaarBackend:
    """Fallback tracker using only OpenCV's bundled cascade classifiers.

    Coarser than the iris mesh, but it needs no extra model files and works
    anywhere OpenCV installs. Good enough for a 9-point calibration.
    """

    name = "opencv-haar"

    def __init__(self):
        import cv2
        self.cv2 = cv2
        base = cv2.data.haarcascades
        self.face_cc = cv2.CascadeClassifier(base + "haarcascade_frontalface_default.xml")
        self.eye_cc = cv2.CascadeClassifier(base + "haarcascade_eye.xml")
        if self.face_cc.empty() or self.eye_cc.empty():
            raise RuntimeError("OpenCV cascade files missing from the install")
        self.face_found = False
        self.blinking = False

    def _iris_in_eye(self, eye_gray):
        cv2 = self.cv2
        h, w = eye_gray.shape
        if h < 12 or w < 12:
            return None
        pad_y, pad_x = int(h * 0.22), int(w * 0.12)
        roi = eye_gray[pad_y:h - pad_y, pad_x:w - pad_x]
        if roi.size == 0:
            return None
        roi = cv2.GaussianBlur(roi, (7, 7), 0)
        thresh_val = float(np.percentile(roi, 8))
        _, mask = cv2.threshold(roi, thresh_val, 255, cv2.THRESH_BINARY_INV)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.moments(mask)
        if m["m00"] < 20:
            return None
        cx = m["m10"] / m["m00"] + pad_x
        cy = m["m01"] / m["m00"] + pad_y
        return cx / w, cy / h

    def process(self, frame):
        cv2 = self.cv2
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self.face_cc.detectMultiScale(gray, 1.2, 5, minSize=(110, 110))
        if len(faces) == 0:
            self.face_found = False
            return None
        self.face_found = True
        fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        upper = gray[fy:fy + int(fh * 0.6), fx:fx + fw]
        eyes = self.eye_cc.detectMultiScale(upper, 1.1, 6,
                                            minSize=(max(18, fw // 9), max(18, fw // 9)))
        if len(eyes) == 0:
            return None
        eyes = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
        readings = []
        for ex, ey, ew, eh in eyes:
            r = self._iris_in_eye(upper[ey:ey + eh, ex:ex + ew])
            if r is not None:
                readings.append(r)
        if not readings:
            return None
        hx = float(np.mean([r[0] for r in readings]))
        hy = float(np.mean([r[1] for r in readings]))
        return hx, hy

    def close(self):
        pass


class MeshBackend:
    """Preferred tracker: MediaPipe FaceMesh with iris refinement."""

    name = "mediapipe-iris"

    def __init__(self):
        import mediapipe as mp
        if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "face_mesh"):
            raise RuntimeError("this mediapipe build has no solutions.face_mesh API")
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        import cv2
        self.cv2 = cv2
        self.face_found = False
        self.blinking = False

    @staticmethod
    def _eye_features(lm, iris_idx, corners, lids):
        ix = float(np.mean([lm[i].x for i in iris_idx]))
        iy = float(np.mean([lm[i].y for i in iris_idx]))
        x1, x2 = lm[corners[0]].x, lm[corners[1]].x
        y1, y2 = lm[corners[0]].y, lm[corners[1]].y
        width = abs(x2 - x1) + 1e-6
        # Horizontal: iris position between the two eye corners (0 = inner side)
        hx = (ix - min(x1, x2)) / width
        # Vertical: iris offset from the corner midline, scaled by eye width
        # (more blink-robust than using the eyelids)
        hy = (iy - (y1 + y2) / 2.0) / width
        lid_open = abs(lm[lids[1]].y - lm[lids[0]].y) / width
        return hx, hy, lid_open

    def process(self, frame):
        """Return (hx, hy) or None if no reliable reading."""
        rgb = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = self.mesh.process(rgb)
        if not res.multi_face_landmarks:
            self.face_found = False
            return None
        self.face_found = True
        lm = res.multi_face_landmarks[0].landmark

        rhx, rhy, r_open = self._eye_features(lm, RIGHT_IRIS, RIGHT_CORNERS, RIGHT_LIDS)
        lhx, lhy, l_open = self._eye_features(lm, LEFT_IRIS, LEFT_CORNERS, LEFT_LIDS)

        self.blinking = (r_open + l_open) / 2.0 < 0.18
        if self.blinking:
            return None

        return ((rhx + lhx) / 2.0, (rhy + lhy) / 2.0)

    def close(self):
        try:
            self.mesh.close()
        except Exception:
            pass


class GazeTracker:
    """Picks the best available backend and hides the difference."""

    def __init__(self):
        self.backend = None
        self.notes = []
        for cls in (MeshBackend, HaarBackend):
            try:
                self.backend = cls()
                break
            except Exception as e:
                self.notes.append(f"{cls.name}: {type(e).__name__}: {e}")
        if self.backend is None:
            raise RuntimeError(" | ".join(self.notes))
        self.name = self.backend.name

    @property
    def face_found(self):
        return self.backend.face_found

    @property
    def blinking(self):
        return self.backend.blinking

    def process(self, frame):
        try:
            return self.backend.process(frame)
        except Exception:
            return None

    def close(self):
        self.backend.close()


def features(hx, hy):
    """Quadratic basis -> handles the mild non-linearity of eye geometry."""
    return np.array([1.0, hx, hy, hx * hy, hx * hx, hy * hy], dtype=np.float64)


class GazeMapper:
    """Maps eye features to screen coordinates via least-squares calibration."""

    def __init__(self):
        self.wx = None
        self.wy = None
        self.error = None

    def fit(self, samples, points):
        A = np.array([features(hx, hy) for hx, hy in samples])
        px = np.array([p[0] for p in points], dtype=np.float64)
        py = np.array([p[1] for p in points], dtype=np.float64)
        self.wx, *_ = np.linalg.lstsq(A, px, rcond=None)
        self.wy, *_ = np.linalg.lstsq(A, py, rcond=None)
        pred = np.stack([A @ self.wx, A @ self.wy], axis=1)
        truth = np.stack([px, py], axis=1)
        self.error = float(np.mean(np.linalg.norm(pred - truth, axis=1)))
        return self.error

    @property
    def ready(self):
        return self.wx is not None

    def predict(self, hx, hy):
        f = features(hx, hy)
        return float(f @ self.wx), float(f @ self.wy)

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, wx=self.wx, wy=self.wy, error=self.error or 0.0)

    def load(self, path):
        if not os.path.exists(path):
            return False
        try:
            d = np.load(path)
            self.wx, self.wy = d["wx"], d["wy"]
            self.error = float(d["error"])
            return True
        except Exception:
            return False


# ----------------------------------------------------------------------------
# Game objects
# ----------------------------------------------------------------------------

class Distractor:
    def __init__(self, pos, kind):
        self.pos = pos
        self.kind = kind
        self.born = time.time()
        self.life = random.uniform(2.5, 4.5)
        self.dwell = 0.0
        self.counted = False

    @property
    def dead(self):
        return time.time() - self.born > self.life

    def draw(self, surf):
        t = time.time() - self.born
        pulse = 0.5 + 0.5 * math.sin(t * 9)
        r = int(DISTRACTOR_RADIUS * (0.8 + 0.25 * pulse))
        colour = (
            int(200 + 40 * pulse),
            int(70 + 60 * pulse),
            int(120 + 40 * pulse),
        )
        if self.kind == 0:
            pygame.draw.circle(surf, colour, self.pos, r, 5)
        elif self.kind == 1:
            rect = pygame.Rect(0, 0, r * 2, r * 2)
            rect.center = self.pos
            pygame.draw.rect(surf, colour, rect, 5, border_radius=8)
        else:
            x, y = self.pos
            pts = [(x, y - r), (x + r, y), (x, y + r), (x - r, y)]
            pygame.draw.polygon(surf, colour, pts, 5)


# ----------------------------------------------------------------------------
# Application
# ----------------------------------------------------------------------------

class App:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption(APP_NAME)
        info = pygame.display.Info()
        self.W, self.H = info.current_w, info.current_h
        self.screen = pygame.display.set_mode((self.W, self.H), pygame.FULLSCREEN)
        self.clock = pygame.time.Clock()
        self.fonts = {}

        self.mouse_mode = False
        self.camera = None
        self.tracker = None
        self.mapper = GazeMapper()
        self.mapper.load(CALIB_FILE)

        self.raw_gaze = None
        self.gaze = None
        self.last_feat = None
        self.status = "starting camera..."
        self.detail = ""

        self.state = "menu"
        self.menu_index = 0
        self.results = None
        self.calib_data = None
        self.game = None

        self._boot_camera()

    # -- helpers ------------------------------------------------------------

    def font(self, size, bold=False):
        key = (size, bold)
        if key not in self.fonts:
            try:
                f = pygame.font.SysFont("segoeui,arial,dejavusans", size, bold=bold)
            except Exception:
                f = pygame.font.Font(None, size)
            self.fonts[key] = f
        return self.fonts[key]

    def text(self, s, size, pos, colour=FG, center=True, bold=False):
        surf = self.font(size, bold).render(s, True, colour)
        rect = surf.get_rect()
        setattr(rect, "center" if center else "topleft", pos)
        self.screen.blit(surf, rect)
        return rect

    def _boot_camera(self):
        self.detail = ""
        self.camera = None
        self.tracker = None
        try:
            cam = Camera()
        except Exception as e:
            self.status = "OpenCV failed to start"
            self.detail = f"{type(e).__name__}: {e}"
            return
        if not cam.ok:
            self.status = "no working webcam - press M for mouse mode, R to retry"
            self.detail = cam.error
            return
        self.camera = cam
        try:
            self.tracker = GazeTracker()
        except Exception as e:
            self.status = "no eye-tracking backend loaded"
            self.detail = str(e)[:300]
            return
        self.status = "camera ready"
        self.detail = f"{cam.info}, tracker: {self.tracker.name}"
        if self.tracker.name != "mediapipe-iris":
            self.detail += "  (mediapipe unavailable - using OpenCV fallback)"

    def update_gaze(self):
        if self.mouse_mode:
            self.gaze = pygame.mouse.get_pos()
            return
        if not (self.camera and self.tracker):
            self.gaze = None
            return
        frame = self.camera.read()
        if frame is None:
            return
        feat = self.tracker.process(frame)
        self.last_feat = feat
        if feat is None:
            self.status = "blink / face lost" if not self.tracker.face_found else "blink"
            return
        self.status = "tracking"
        if not self.mapper.ready:
            return
        x, y = self.mapper.predict(*feat)
        x = max(0, min(self.W - 1, x))
        y = max(0, min(self.H - 1, y))
        if self.gaze is None:
            self.gaze = (x, y)
        else:
            gx = self.gaze[0] + (x - self.gaze[0]) * (1 - SMOOTHING)
            gy = self.gaze[1] + (y - self.gaze[1]) * (1 - SMOOTHING)
            self.gaze = (gx, gy)

    def draw_preview(self):
        if self.mouse_mode or not self.camera:
            return
        frame = self.camera.read()
        if frame is None:
            return
        import cv2
        small = cv2.resize(frame, (192, 144))
        small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        surf = pygame.surfarray.make_surface(small.swapaxes(0, 1))
        pos = (self.W - 192 - 24, 24)
        self.screen.blit(surf, pos)
        colour = GOOD if self.status == "tracking" else WARN
        pygame.draw.rect(self.screen, colour, (*pos, 192, 144), 2)

    def draw_cursor(self):
        if self.gaze is None:
            return
        x, y = int(self.gaze[0]), int(self.gaze[1])
        pygame.draw.circle(self.screen, ACCENT, (x, y), 16, 2)
        pygame.draw.circle(self.screen, ACCENT, (x, y), 4)

    # -- menu ---------------------------------------------------------------

    MENU = [
        ("Start focus round (60s)", "game"),
        ("Calibrate eye tracking", "calib"),
        ("View past sessions", "history"),
        ("Quit", "quit"),
    ]

    def draw_menu(self):
        self.screen.fill(BG)
        self.text(APP_NAME, 58, (self.W // 2, self.H // 5), FG, bold=True)
        self.text("Train sustained attention with your eyes.", 26,
                  (self.W // 2, self.H // 5 + 54), MUTED)

        y = self.H // 2 - 40
        for i, (label, _) in enumerate(self.MENU):
            selected = i == self.menu_index
            colour = ACCENT if selected else FG
            prefix = ">  " if selected else "   "
            self.text(prefix + label, 34, (self.W // 2, y), colour, bold=selected)
            y += 56

        cal = f"calibrated (avg error {self.mapper.error:.0f}px)" if self.mapper.ready \
            else "not calibrated - calibrate before playing"
        self.text(cal, 22, (self.W // 2, self.H - 120),
                  GOOD if self.mapper.ready else WARN)
        mode = "MOUSE MODE" if self.mouse_mode else f"camera: {self.status}"
        self.text(f"{mode}   |   M = mouse mode   |   R = retry camera   |   ESC = quit",
                  20, (self.W // 2, self.H - 80), MUTED)
        if self.detail and not self.mouse_mode:
            colour = MUTED if self.camera and self.tracker else BAD
            self.text(self.detail[:150], 18, (self.W // 2, self.H - 50), colour)
        self.draw_preview()

    # -- calibration --------------------------------------------------------

    def start_calibration(self):
        if self.mouse_mode:
            self.state = "menu"
            return
        mx, my = int(self.W * 0.12), int(self.H * 0.14)
        pts = [(x, y)
               for y in (my, self.H // 2, self.H - my)
               for x in (mx, self.W // 2, self.W - mx)]
        random.shuffle(pts)
        self.calib_data = {
            "points": pts, "index": 0, "t0": time.time(),
            "samples": [], "collected_pts": [], "buffer": [],
        }
        self.state = "calib"

    def update_calibration(self):
        c = self.calib_data
        if c["index"] >= len(c["points"]):
            if len(c["samples"]) >= 6:
                err = self.mapper.fit(c["samples"], c["collected_pts"])
                self.mapper.save(CALIB_FILE)
                self.status = f"calibrated (error {err:.0f}px)"
            self.state = "menu"
            return

        elapsed = time.time() - c["t0"]
        # 0.0-0.9s: move eyes.  0.9-2.0s: collect.
        if elapsed > 0.9 and self.last_feat is not None:
            c["buffer"].append(self.last_feat)
        if elapsed > 2.0:
            if len(c["buffer"]) >= 5:
                arr = np.array(c["buffer"])
                c["samples"].append(tuple(np.median(arr, axis=0)))
                c["collected_pts"].append(c["points"][c["index"]])
            c["buffer"] = []
            c["index"] += 1
            c["t0"] = time.time()

    def draw_calibration(self):
        c = self.calib_data
        self.screen.fill(BG)
        if c["index"] >= len(c["points"]):
            return
        pt = c["points"][c["index"]]
        elapsed = time.time() - c["t0"]
        collecting = elapsed > 0.9
        pulse = 0.5 + 0.5 * math.sin(elapsed * 7)

        pygame.draw.circle(self.screen, (40, 46, 62), pt, 42)
        pygame.draw.circle(self.screen, GOOD if collecting else ACCENT, pt,
                           int(18 + 8 * pulse), 3)
        pygame.draw.circle(self.screen, FG, pt, 6)

        self.text("Keep your head still. Look directly at the dot.", 30,
                  (self.W // 2, 70), FG)
        self.text(f"Point {c['index'] + 1} of {len(c['points'])}", 24,
                  (self.W // 2, 112), MUTED)
        if not self.tracker or not self.tracker.face_found:
            self.text("face not detected - move into frame / add light", 24,
                      (self.W // 2, self.H - 70), BAD)
        self.draw_preview()

    # -- game ---------------------------------------------------------------

    def start_game(self):
        if not (self.mapper.ready or self.mouse_mode):
            self.start_calibration()
            return
        self.game = {
            "t0": time.time(),
            "target": (self.W // 2, self.H // 2),
            "next_move": time.time() + random.uniform(TARGET_MOVE_MIN, TARGET_MOVE_MAX),
            "moved_at": time.time(),
            "reacted": True,
            "reactions": [],
            "on_target": 0.0,
            "streak": 0.0,
            "best_streak": 0.0,
            "distractions": 0,
            "focus": 0.6,
            "distractors": [],
            "next_distractor": time.time() + 3.0,
            "last": time.time(),
            "trace": deque(maxlen=40),
        }
        self.state = "game"

    def _move_target(self):
        g = self.game
        m = 140
        while True:
            pt = (random.randint(m, self.W - m), random.randint(m, self.H - m))
            if math.dist(pt, g["target"]) > self.W * 0.25:
                g["target"] = pt
                break
        g["moved_at"] = time.time()
        g["reacted"] = False
        g["next_move"] = time.time() + random.uniform(TARGET_MOVE_MIN, TARGET_MOVE_MAX)

    def update_game(self):
        g = self.game
        now = time.time()
        dt = now - g["last"]
        g["last"] = now

        if now - g["t0"] >= ROUND_SECONDS:
            self.finish_game()
            return

        if now >= g["next_move"]:
            self._move_target()

        # spawn distractors
        if now >= g["next_distractor"]:
            m = 120
            for _ in range(12):
                pt = (random.randint(m, self.W - m), random.randint(m, self.H - m))
                if math.dist(pt, g["target"]) > TARGET_RADIUS * 4:
                    g["distractors"].append(Distractor(pt, random.randint(0, 2)))
                    break
            g["next_distractor"] = now + random.uniform(2.0, 4.0)
        g["distractors"] = [d for d in g["distractors"] if not d.dead]

        if self.gaze is None:
            return
        g["trace"].append(self.gaze)

        on = math.dist(self.gaze, g["target"]) <= TARGET_RADIUS
        if on:
            g["on_target"] += dt
            g["streak"] += dt
            g["best_streak"] = max(g["best_streak"], g["streak"])
            g["focus"] = min(1.0, g["focus"] + dt * 0.35)
            if not g["reacted"]:
                g["reactions"].append(now - g["moved_at"])
                g["reacted"] = True
        else:
            g["streak"] = 0.0
            g["focus"] = max(0.0, g["focus"] - dt * 0.22)

        for d in g["distractors"]:
            if math.dist(self.gaze, d.pos) <= DISTRACTOR_RADIUS:
                d.dwell += dt
                if d.dwell >= DWELL_TO_DISTRACT and not d.counted:
                    d.counted = True
                    g["distractions"] += 1
                    g["focus"] = max(0.0, g["focus"] - 0.12)
            else:
                d.dwell = max(0.0, d.dwell - dt)

    def draw_game(self):
        g = self.game
        now = time.time()
        remaining = max(0.0, ROUND_SECONDS - (now - g["t0"]))
        self.screen.fill(BG)

        # calm background wash tied to focus level
        wash = pygame.Surface((self.W, self.H))
        wash.fill((int(12 + 20 * g["focus"]), int(18 + 30 * g["focus"]), int(30 + 30 * g["focus"])))
        wash.set_alpha(120)
        self.screen.blit(wash, (0, 0))

        for d in g["distractors"]:
            d.draw(self.screen)

        # target
        on = self.gaze is not None and math.dist(self.gaze, g["target"]) <= TARGET_RADIUS
        pulse = 0.5 + 0.5 * math.sin(now * 2.2)
        colour = GOOD if on else ACCENT
        pygame.draw.circle(self.screen, colour, g["target"],
                           int(TARGET_RADIUS + 10 * pulse), 3)
        pygame.draw.circle(self.screen, colour, g["target"], TARGET_RADIUS, 0 if on else 4)
        pygame.draw.circle(self.screen, BG, g["target"], TARGET_RADIUS - 14)
        pygame.draw.circle(self.screen, colour, g["target"], 8)

        # HUD
        pct = (g["on_target"] / max(0.001, now - g["t0"])) * 100
        self.text(f"{remaining:0.0f}s", 40, (self.W // 2, 46), FG, bold=True)
        self.text(f"focus  {pct:4.0f}%", 24, (60, 34), MUTED, center=False)
        self.text(f"streak {g['streak']:4.1f}s", 24, (60, 66), MUTED, center=False)
        self.text(f"pulled away  {g['distractions']}", 24, (60, 98),
                  BAD if g["distractions"] else MUTED, center=False)

        # focus meter
        bar_w, bar_h = int(self.W * 0.5), 12
        bx, by = (self.W - bar_w) // 2, self.H - 60
        pygame.draw.rect(self.screen, (40, 46, 62), (bx, by, bar_w, bar_h), border_radius=6)
        fill = int(bar_w * g["focus"])
        fc = GOOD if g["focus"] > 0.6 else (WARN if g["focus"] > 0.3 else BAD)
        if fill > 0:
            pygame.draw.rect(self.screen, fc, (bx, by, fill, bar_h), border_radius=6)

        self.draw_cursor()
        self.draw_preview()

    def finish_game(self):
        g = self.game
        duration = time.time() - g["t0"]
        pct = (g["on_target"] / duration) * 100
        rt = (sum(g["reactions"]) / len(g["reactions"]) * 1000) if g["reactions"] else 0
        score = int(pct * 10 - g["distractions"] * 20 + g["best_streak"] * 5)
        self.results = {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "focus_pct": round(pct, 1),
            "best_streak": round(g["best_streak"], 1),
            "distractions": g["distractions"],
            "reaction_ms": int(rt),
            "score": max(0, score),
        }
        self.save_session(self.results)
        self.state = "results"

    @staticmethod
    def save_session(r):
        os.makedirs(DATA_DIR, exist_ok=True)
        new = not os.path.exists(SESSION_FILE)
        with open(SESSION_FILE, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(r.keys()))
            if new:
                w.writeheader()
            w.writerow(r)

    @staticmethod
    def load_sessions(limit=10):
        if not os.path.exists(SESSION_FILE):
            return []
        with open(SESSION_FILE, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        return rows[-limit:][::-1]

    def draw_results(self):
        r = self.results
        self.screen.fill(BG)
        self.text("Round complete", 52, (self.W // 2, self.H // 5), FG, bold=True)

        rows = [
            ("Time on target", f"{r['focus_pct']}%"),
            ("Longest unbroken focus", f"{r['best_streak']}s"),
            ("Times pulled away", str(r["distractions"])),
            ("Avg. time to find target", f"{r['reaction_ms']} ms"),
            ("Score", str(r["score"])),
        ]
        y = self.H // 2 - 90
        for label, value in rows:
            self.text(label, 28, (self.W // 2 - 40, y), MUTED, center=False)
            self.text(value, 28, (self.W // 2 + 220, y), FG, center=False, bold=True)
            y += 52

        self.text("ENTER = play again     ESC = menu", 24,
                  (self.W // 2, self.H - 90), MUTED)

    def draw_history(self):
        self.screen.fill(BG)
        self.text("Recent sessions", 46, (self.W // 2, 100), FG, bold=True)
        rows = self.load_sessions()
        if not rows:
            self.text("No sessions yet.", 26, (self.W // 2, self.H // 2), MUTED)
        else:
            x0 = self.W // 2 - 420
            hdr = ["date", "focus_pct", "best_streak", "distractions", "reaction_ms", "score"]
            labels = ["Date", "Focus %", "Streak", "Pulled away", "Reaction", "Score"]
            y = 190
            for i, lab in enumerate(labels):
                self.text(lab, 22, (x0 + i * 150, y), MUTED, center=False, bold=True)
            y += 40
            for row in rows:
                for i, k in enumerate(hdr):
                    self.text(str(row.get(k, "")), 22, (x0 + i * 150, y), FG, center=False)
                y += 34
        self.text("ESC = menu", 24, (self.W // 2, self.H - 80), MUTED)

    # -- main loop ----------------------------------------------------------

    def handle_event(self, e):
        if e.type == pygame.QUIT:
            return False
        if e.type != pygame.KEYDOWN:
            return True

        if e.key == pygame.K_m:
            self.mouse_mode = not self.mouse_mode
            self.gaze = None
            pygame.mouse.set_visible(self.mouse_mode)
            return True

        if self.state == "menu":
            if e.key in (pygame.K_UP, pygame.K_w):
                self.menu_index = (self.menu_index - 1) % len(self.MENU)
            elif e.key in (pygame.K_DOWN, pygame.K_s):
                self.menu_index = (self.menu_index + 1) % len(self.MENU)
            elif e.key in (pygame.K_RETURN, pygame.K_SPACE):
                action = self.MENU[self.menu_index][1]
                if action == "quit":
                    return False
                if action == "game":
                    self.start_game()
                elif action == "calib":
                    self.start_calibration()
                else:
                    self.state = "history"
            elif e.key == pygame.K_ESCAPE:
                return False
            elif e.key == pygame.K_c:
                self.start_calibration()
            elif e.key == pygame.K_r:
                if self.camera:
                    self.camera.release()
                if self.tracker:
                    self.tracker.close()
                self.status = "retrying..."
                self._boot_camera()
        else:
            if e.key == pygame.K_ESCAPE:
                self.state = "menu"
            elif e.key in (pygame.K_RETURN, pygame.K_SPACE) and self.state == "results":
                self.start_game()
        return True

    def run(self):
        pygame.mouse.set_visible(False)
        running = True
        while running:
            for e in pygame.event.get():
                running = self.handle_event(e) and running

            self.update_gaze()

            if self.state == "menu":
                self.draw_menu()
            elif self.state == "calib":
                self.update_calibration()
                if self.state == "calib":
                    self.draw_calibration()
            elif self.state == "game":
                self.update_game()
                if self.state == "game":
                    self.draw_game()
            elif self.state == "results":
                self.draw_results()
            elif self.state == "history":
                self.draw_history()

            pygame.display.flip()
            self.clock.tick(60)

        self.shutdown()

    def shutdown(self):
        if self.camera:
            self.camera.release()
        if self.tracker:
            self.tracker.close()
        pygame.quit()


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    try:
        App().run()
    except Exception:
        import traceback
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(os.path.join(DATA_DIR, "error.log"), "w", encoding="utf-8") as f:
            traceback.print_exc(file=f)
        traceback.print_exc()
        try:
            pygame.quit()
        except Exception:
            pass
        raise


if __name__ == "__main__":
    main()

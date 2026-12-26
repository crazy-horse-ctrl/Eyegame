"""
Setup checker for Eye-Tracking Focus Trainer.
Run:  python check_setup.py
It prints exactly what is installed, what is broken, and what to do next.
"""

import platform
import sys
import time

OK = "[ OK ]"
BAD = "[FAIL]"
WARN = "[WARN]"

problems = []


def line(tag, msg):
    print(f"{tag} {msg}")


print("=" * 62)
print(" Eye-Tracking Focus Trainer - setup check")
print("=" * 62)

# --- Python -----------------------------------------------------------------
v = sys.version_info
line(OK if (3, 9) <= (v.major, v.minor) <= (3, 12) else BAD,
     f"Python {v.major}.{v.minor}.{v.micro}  ({platform.machine()})")
print(f"       interpreter: {sys.executable}")
if not ((3, 9) <= (v.major, v.minor) <= (3, 12)):
    problems.append("Python version unsupported by mediapipe. Install Python 3.11 "
                    "and rebuild the virtual environment.")
if platform.machine().endswith("32"):
    problems.append("You are on 32-bit Python. mediapipe needs 64-bit.")

# --- packages ---------------------------------------------------------------
for name, mod in [("numpy", "numpy"), ("opencv-python", "cv2"),
                  ("pygame", "pygame"), ("mediapipe", "mediapipe")]:
    try:
        m = __import__(mod)
        line(OK, f"{name} {getattr(m, '__version__', '?')}")
    except Exception as e:
        line(BAD, f"{name} - {type(e).__name__}: {e}")
        problems.append(f"{name} did not import. Run: pip install {name}")

# --- mediapipe face mesh ----------------------------------------------------
mesh_ok = False
try:
    import mediapipe as mp
    fm = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
    fm.close()
    mesh_ok = True
    line(OK, "mediapipe FaceMesh with iris refinement loads")
except Exception as e:
    line(WARN, f"mediapipe FaceMesh unavailable - {type(e).__name__}: {e}")
    print("       the app will fall back to the OpenCV tracker (less precise)")

# --- cameras ----------------------------------------------------------------
found = []
try:
    import cv2
    if sys.platform.startswith("win"):
        backends = [(cv2.CAP_DSHOW, "DirectShow"), (cv2.CAP_MSMF, "MediaFoundation")]
    else:
        backends = [(cv2.CAP_ANY, "auto")]
    for i in range(4):
        for flag, bname in backends:
            cap = cv2.VideoCapture(i, flag)
            if cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.4)
                    ok, frame = cap.read()
                if ok and frame is not None:
                    line(OK, f"camera index {i} via {bname} -> frame {frame.shape[1]}x{frame.shape[0]}")
                    found.append(i)
                else:
                    line(WARN, f"camera index {i} via {bname} opens but returns no frames")
            cap.release()
    if not found:
        problems.append("No camera delivered a frame. Close Zoom/Teams/Camera app, then "
                        "check Settings > Privacy & security > Camera > 'Let desktop apps "
                        "access your camera' is ON.")
except Exception as e:
    line(BAD, f"camera probe crashed - {type(e).__name__}: {e}")
    problems.append("OpenCV cannot talk to the camera subsystem. Install the Microsoft "
                    "Visual C++ 2015-2022 Redistributable (x64).")

# --- cascades (fallback tracker) -------------------------------------------
try:
    import cv2
    c = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    line(OK if not c.empty() else BAD, "OpenCV cascade files present (fallback tracker)")
except Exception as e:
    line(WARN, f"cascade check failed: {e}")

print("-" * 62)
if problems:
    print("PROBLEMS TO FIX:\n")
    for i, p in enumerate(problems, 1):
        print(f"  {i}. {p}\n")
else:
    print("Everything needed is working. Run:  python eye_focus_trainer.py")
    if not mesh_ok:
        print("(Running on the OpenCV fallback tracker - usable, just coarser.)")
print("=" * 62)
input("\nPress Enter to close...")

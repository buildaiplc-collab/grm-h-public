"""Launch hierarchical Pong live and record its window to mp4."""
import subprocess, sys, time, os
import numpy as np
import cv2
import win32gui
from PIL import ImageGrab

ROOT = r"C:\Users\ola\downloads\ctm"
OUT = os.path.join(ROOT, "grmi_live_demo.mp4")
SECONDS = 20

proc = subprocess.Popen([sys.executable, "-m", "grmi.pong_hierarchical_live"], cwd=ROOT)
print("launched pid", proc.pid, flush=True)
time.sleep(4)

hwnd = None
for _ in range(30):
    def cb(h, _):
        global hwnd
        t = win32gui.GetWindowText(h)
        if "GRM-I Hierarchical" in t:
            hwnd = h
    win32gui.EnumWindows(cb, None)
    if hwnd: break
    time.sleep(0.5)
if not hwnd:
    print("window not found"); proc.kill(); sys.exit(1)
win32gui.SetForegroundWindow(hwnd)
left, top, right, bottom = win32gui.GetWindowRect(hwnd)
print("rect", left, top, right, bottom, flush=True)
w, h = right-left, bottom-top
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(OUT, fourcc, 20.0, (w, h))
start = time.time(); frames = 0
while time.time() - start < SECONDS:
    img = ImageGrab.grab(bbox=(left, top, right, bottom)).convert("RGB")
    frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    writer.write(frame); frames += 1
    time.sleep(0.05)
writer.release()
print(f"saved {OUT} frames={frames} size={os.path.getsize(OUT)}")

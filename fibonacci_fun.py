#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fibonacci Fun — 40s OpenCV Visualization (Fullscreen)
- Shows a golden-angle bloom while highlighting Fibonacci milestones
- Displays live F(n+1)/F(n) ratio converging to φ
- Pops up in fullscreen immediately; press ESC to quit early
"""
import cv2
import numpy as np
import math
import time
from collections import deque

# ---------------------------- Settings ----------------------------
DURATION_SEC = 100
FPS = 30
W, H = 1280, 720
WINDOW_NAME = "Fibonacci Fun"
SAVE_VIDEO = False  # set True to also save MP4
OUTPUT_PATH = "fibonacci_fun.mp4"

# ------------------------ Helper Functions ------------------------
def fib_sequence_up_to(n_max: int):
    seq = [0, 1]
    while seq[-1] < n_max:
        seq.append(seq[-1] + seq[-2])
    return seq[1:]

def nice_text(img, text, org, scale=0.8, color=(255,255,255), thickness=2, align="lt"):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = org
    if align in ("rt","rb"): x = x - tw
    if align in ("lb","cb","rb"): y = y + th
    if align in ("ct","cb"): x = x - tw//2
    cv2.putText(img, text, (int(x), int(y)), font, scale, color, thickness, cv2.LINE_AA)

def ease_out_cubic(t):
    return 1 - (1 - t)**3

# ------------------------- Precomputations ------------------------
TOTAL_FRAMES = int(DURATION_SEC * FPS)
phi = (1 + 5**0.5) / 2
golden_angle = np.deg2rad(137.50776405003785)
MAX_POINTS = 400
fib_seq = fib_sequence_up_to(max(MAX_POINTS, 400))
fib_set = set(fib_seq)
ratio_history = deque(maxlen=80)

cx, cy = W//2, H//2
b_golden = np.log(phi) / (np.pi/2)

def hsv_to_bgr(h, s=200, v=255):
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0,0])

# ---------------------------- Setup GUI ---------------------------
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

writer = None
if SAVE_VIDEO:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, FPS, (W, H))

# ---------------------------- Main Loop ---------------------------
for frame_idx in range(TOTAL_FRAMES):
    t = frame_idx / (TOTAL_FRAMES - 1 + 1e-9)
    t_ease = ease_out_cubic(t)

    # ✅ FIXED BACKGROUND GENERATION
    bg = np.linspace(20, 60, W, dtype=np.uint8)
    r_channel = np.tile(bg, (H, 1))
    g_channel = np.tile(bg[::-1], (H, 1))
    b_channel = np.tile((bg * 0.8 + 10).astype(np.uint8), (H, 1))
    img = cv2.merge((r_channel, g_channel, b_channel))

    n_points = int(10 + t_ease * (MAX_POINTS - 10))
    max_r = min(W, H) * 0.45
    a_fermat = max_r / math.sqrt(MAX_POINTS + 1)
    is_fib_milestone = (n_points in fib_set)

    for i in range(n_points):
        theta = i * golden_angle
        r = a_fermat * math.sqrt(i)
        x = int(cx + r * math.cos(theta))
        y = int(cy + r * math.sin(theta))
        hue = int((i * 3) % 180)
        color = hsv_to_bgr(hue, 220, 240 if is_fib_milestone else 200)
        radius = 3 + (1 if i in fib_set else 0)
        cv2.circle(img, (x, y), radius, color, -1, lineType=cv2.LINE_AA)

    # Golden spiral overlay
    theta_max = 6 * np.pi * (0.4 + 0.6*t_ease)
    a_spiral = 3
    pts = []
    for th in np.linspace(0, theta_max, 400):
        r = a_spiral * math.exp(b_golden * th)
        r_scaled = r * (max_r / (a_spiral * math.exp(b_golden * theta_max+1e-6))) * 0.98
        px = int(cx + r_scaled * math.cos(th))
        py = int(cy + r_scaled * math.sin(th))
        pts.append([px, py])
    pts = np.array(pts, dtype=np.int32)
    cv2.polylines(img, [pts], False, (255, 220, 120), 2, lineType=cv2.LINE_AA)

    # Fibonacci ratio visualization
    n_used = 2
    for k in range(2, len(fib_seq)-1):
        if fib_seq[k] <= n_points:
            n_used = k
        else:
            break
    ratio = fib_seq[n_used+1] / max(1, fib_seq[n_used])
    ratio_history.append(ratio)

    # HUD
    nice_text(img, "Fibonacci Phyllotaxis Golden Spiral", (20, 40), scale=0.9, color=(255,255,255))
    nice_text(img, f"F(n+1)/F(n) = {ratio:.6f} ", (20, 80), scale=0.8, color=(180,255,200))
    nice_text(img, f"Points: {n_points}", (20, 110), scale=0.8, color=(200,255,180))
    if is_fib_milestone:
        cv2.circle(img, (cx, cy), int(max_r*0.98), (255,255,255), 4, lineType=cv2.LINE_AA)
        nice_text(img, f"Milestone: {n_points}", (20, 140), scale=0.9, color=(255,220,120))

    cv2.imshow(WINDOW_NAME, img)
    if writer: writer.write(img)
    if cv2.waitKey(1) & 0xFF == 27:
        break

if writer: writer.release()
cv2.destroyAllWindows()

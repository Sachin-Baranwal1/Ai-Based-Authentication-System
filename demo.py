"""Live presentation demo: shows what each configuration (A, B, C) would decide, in real time.
Hold up a printed photo or a phone video of an enrolled person: A (face only) says GRANTED,
while B/C (with liveness) say DENIED. Then blink yourself: C says GRANTED."""
import time
from collections import deque
import cv2
import numpy as np
import config
from authenticate import MODES, decide, put_lines, draw_box
from face_utils import read_frame
from liveness import BlinkCounter, texture_score

WINDOW = config.CAPTURE_WINDOW_SEC


def run_demo(engine, eyes, cap, db):
    print("Demo running: a window named 'Face authentication' should open (check the taskbar if it is hidden). Press q in that window to quit.")
    bc = BlinkCounter()
    blink_times, embs, tex = deque(), deque(maxlen=5), deque(maxlen=15)
    while True:
        frame = read_frame(cap)
        if frame is None:
            continue
        now = time.time()
        det, face, emb = engine.process(frame)
        ear = None
        if det is not None:
            embs.append(emb)
            tex.append(texture_score(face))
            ear = eyes.ear(frame)
            if bc.update(ear):
                blink_times.append(now)
        while blink_times and now - blink_times[0] > WINDOW:
            blink_times.popleft()

        if embs:
            m = np.mean(embs, axis=0)
            user, dist = db.nearest(m / (np.linalg.norm(m) + 1e-9))
        else:
            user, dist = None, float("inf")
        match_ok = dist < config.MATCH_THRESHOLD
        blink_ok = len(blink_times) >= 1
        tmed = float(np.median(tex)) if tex else 0.0
        texture_ok = tmed >= config.TEXTURE_VAR_THRESHOLD

        draw_box(frame, det)
        who = user["name"] if (user and match_ok) else "unknown"
        put_lines(frame, [f"identity: {who}   distance: {dist:.2f} (tau {config.MATCH_THRESHOLD})",
                          f"EAR: {ear if ear is None else round(ear, 2)}   blinks in last {WINDOW:.0f}s: {len(blink_times)}",
                          f"texture: {tmed:.0f} (min {config.TEXTURE_VAR_THRESHOLD:.0f})   [r] reset  [q] quit"])
        for i, mode in enumerate("ABC"):
            ok = decide(mode, match_ok, blink_ok, texture_ok)
            put_lines(frame, [f"{mode}: {MODES[mode]:<30} {'GRANTED' if ok else 'DENIED'}"],
                      color=(0, 220, 0) if ok else (0, 0, 255), y=config.FRAME_H - 70 + i * 22)
        cv2.imshow("Face authentication", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break
        if key == ord("r"):
            bc, blink_times = BlinkCounter(), deque()

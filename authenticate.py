"""One authentication attempt: capture window -> match + liveness -> decision fusion."""
import time
import cv2
import numpy as np
import config
from face_utils import read_frame
from liveness import BlinkCounter, texture_score

MODES = {"A": "face only", "B": "face + blink", "C": "face + blink + texture (full)"}


def decide(mode, match_ok, blink_ok, texture_ok):
    """Decision fusion. Mode C is the proposed system; A and B are ablations."""
    if mode == "A":
        return match_ok
    if mode == "B":
        return match_ok and blink_ok
    return match_ok and blink_ok and texture_ok


def put_lines(frame, lines, color=(255, 255, 255), x=10, y=24):
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (x, y + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(frame, text, (x, y + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)


def draw_box(frame, det, color=(0, 255, 0)):
    if det is not None:
        b = det["box"].astype(int)
        cv2.rectangle(frame, (b[0], b[1]), (b[2], b[3]), color, 2)


def mean_embedding(embs):
    m = np.mean(embs[-10:], axis=0)
    return (m / (np.linalg.norm(m) + 1e-9)).astype(np.float32)


def run_attempt(engine, eyes, cap, db, claimed=None, window=None, show=True,
                early_exit=True, title="Authenticate"):
    """Capture for up to `window` seconds and return all measured signals.

    claimed: compare against this user's template (used for impostor trials);
             otherwise the nearest enrolled user is used.
    Returns None if aborted with ESC.
    """
    window = window or config.CAPTURE_WINDOW_SEC
    bc, embs, tex = BlinkCounter(), [], []
    t0, last_ear = time.time(), None
    while time.time() - t0 < window:
        frame = read_frame(cap)
        if frame is None:
            continue
        det, face, emb = engine.process(frame)
        if det is not None:
            embs.append(emb)
            tex.append(texture_score(face))
            last_ear = eyes.ear(frame)
            bc.update(last_ear)
        if show:
            draw_box(frame, det)
            ear_txt = f"{last_ear:.2f}" if last_ear is not None else "-"
            put_lines(frame, [f"{title}: look at the camera and blink",
                              f"blinks: {bc.blinks}   EAR: {ear_txt}   time: {time.time() - t0:.1f}s"])
            cv2.imshow("Face authentication", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                return None
        if early_exit and bc.blinks >= 1 and len(embs) >= config.MIN_FRAMES_FOR_DECISION:
            break

    out = dict(face_found=bool(embs), blinks=bc.blinks, blink_ok=bc.blinks >= 1,
               texture=float(np.median(tex)) if tex else 0.0, n_frames=len(embs),
               user=None, distance=float("inf"))
    out["texture_ok"] = out["texture"] >= config.TEXTURE_VAR_THRESHOLD
    if embs:
        emb = mean_embedding(embs)
        if claimed:
            u = db.get_user(claimed)
            if u is not None:
                out["user"], out["distance"] = u, float(np.linalg.norm(u["embedding"] - emb))
        else:
            out["user"], out["distance"] = db.nearest(emb)
    out["match_ok"] = out["distance"] < config.MATCH_THRESHOLD
    return out


def authenticate(engine, eyes, cap, db, mode="C", show=True):
    r = run_attempt(engine, eyes, cap, db, show=show)
    if r is None:
        return None
    granted = decide(mode, r["match_ok"], r["blink_ok"], r["texture_ok"])
    uid = r["user"]["user_id"] if r["user"] else None
    db.log_attempt(uid,
                   "Live" if (r["blink_ok"] and r["texture_ok"]) else "Spoof",
                   "Match" if r["match_ok"] else "No Match",
                   "Granted" if granted else "Denied")
    r["granted"] = granted
    return r

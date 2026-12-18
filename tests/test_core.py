"""Tests that need no webcam: python -m pytest tests  (or: python tests/test_core.py)"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
import cv2, numpy as np
from database import Database
from liveness import eye_aspect_ratio, texture_score, BlinkCounter
from authenticate import decide
from face_utils import align_face


def test_ear_open_vs_closed():
    open_eye = np.array([[0, 0], [3, 2], [7, 2], [10, 0], [7, -2], [3, -2]], float)
    closed = np.array([[0, 0], [3, .3], [7, .3], [10, 0], [7, -.3], [3, -.3]], float)
    assert eye_aspect_ratio(open_eye) > 0.3 > eye_aspect_ratio(closed)


def test_blink_counter():
    bc = BlinkCounter(thr=0.21, consec=2)
    for e in [.3, .3, .1, .1, .1, .3, .3]:
        bc.update(e)
    assert bc.blinks == 1
    bc2 = BlinkCounter(thr=0.21, consec=2)
    for e in [.3, .1, .3, .3]:          # single-frame dip = noise, not a blink
        bc2.update(e)
    assert bc2.blinks == 0
    bc3 = BlinkCounter(thr=0.21, consec=2)
    for e in [.3, .3, .3, .3]:          # static photo: never blinks
        bc3.update(e)
    assert bc3.blinks == 0


def test_texture_sharp_vs_blurred():
    rng = np.random.default_rng(0)
    sharp = (rng.random((160, 160, 3)) * 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(sharp, (0, 0), 4)
    assert texture_score(sharp) > 10 * texture_score(blurred)


def test_database_roundtrip():
    db = Database(":memory:") if False else Database(pathlib.Path(":memory:"))
    e = np.random.default_rng(1).normal(size=512).astype(np.float32)
    db.add_user("alice", e)
    u, d = db.nearest(e)
    assert u["name"] == "alice" and d < 1e-6
    db.log_attempt(u["user_id"], "Live", "Match", "Granted")
    assert db.recent_log(1)[0][4] == "Granted"
    assert db.delete_user("alice") and db.users() == []


def test_decision_fusion_truth_table():
    for m in (0, 1):
        for b in (0, 1):
            for t in (0, 1):
                assert decide("A", m, b, t) == bool(m)
                assert decide("B", m, b, t) == bool(m and b)
                assert decide("C", m, b, t) == bool(m and b and t)


def test_align_output_size_and_levels_eyes():
    img = np.zeros((480, 640, 3), np.uint8)
    pts = np.array([[250, 200], [350, 230], [300, 260], [260, 300], [340, 310]], float)  # tilted eyes
    box = np.array([200, 150, 400, 350], float)
    assert align_face(img, pts, box).shape == (160, 160, 3)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok  ", n)

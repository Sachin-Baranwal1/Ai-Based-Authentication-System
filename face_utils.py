"""Face detection (MTCNN), landmark-based alignment, and FaceNet embeddings (PyTorch)."""
import sys
import time

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
import config


def align_face(frame_bgr, points, box, size=config.FACE_SIZE):
    """Rotate so the eyes are level, then crop a square around the face and resize."""
    h, w = frame_bgr.shape[:2]
    (lx, ly), (rx, ry) = points[0], points[1]            # MTCNN: left eye, right eye
    angle = float(np.degrees(np.arctan2(ry - ly, rx - lx)))
    M = cv2.getRotationMatrix2D(((lx + rx) / 2.0, (ly + ry) / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(frame_bgr, M, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    cx, cy = M @ np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0, 1.0])
    side = max(box[2] - box[0], box[3] - box[1]) * 1.25
    x1, y1 = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
    x2, y2 = int(min(cx + side / 2, w)), int(min(cy + side / 2, h))
    if x2 - x1 < 20 or y2 - y1 < 20:
        return None
    return cv2.resize(rotated[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA)


class FaceEngine:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.mtcnn = MTCNN(keep_all=True, device=self.device, post_process=False)
        # Pre-trained FaceNet (Inception-ResNet-v1, VGGFace2 weights). Output is L2-normalised.
        self.net = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)
        self.dim = 512

    def detect(self, frame_bgr):
        """Largest face: dict(box, prob, points) or None."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        boxes, probs, points = self.mtcnn.detect(rgb, landmarks=True)
        if boxes is None:
            return None
        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
        i = int(np.argmax(areas))
        if probs[i] is None or probs[i] < config.MIN_FACE_PROB:
            return None
        return dict(box=boxes[i], prob=float(probs[i]), points=points[i])

    @torch.no_grad()
    def embed(self, face_bgr):
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        x = torch.from_numpy((rgb - 127.5) / 128.0).permute(2, 0, 1).unsqueeze(0).to(self.device)
        return self.net(x)[0].cpu().numpy().astype(np.float32)

    def process(self, frame_bgr):
        """detect -> align -> embed. Returns (det, face_crop, embedding) or (None, None, None)."""
        det = self.detect(frame_bgr)
        if det is None:
            return None, None, None
        face = align_face(frame_bgr, det["points"], det["box"])
        if face is None:
            return None, None, None
        return det, face, self.embed(face)


def open_camera():
    # On Windows the default backend (MSMF) can hang or return no frames; DirectShow is more reliable.
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(config.CAMERA_INDEX, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_H)
    if not cap.isOpened():
        raise RuntimeError("Could not open the webcam. Try CAMERA_INDEX = 1 in config.py.")
    for _ in range(40):                       # warm-up: first frames are often empty
        ok, _frame = cap.read()
        if ok:
            print("Camera ready.")
            return cap
        time.sleep(0.1)
    cap.release()
    raise RuntimeError(
        "The camera opened but returns no frames. Close other apps using it (Zoom, Teams, browser tabs), "
        "check Windows Settings > Privacy & security > Camera (allow desktop apps), "
        "or try CAMERA_INDEX = 1 in config.py. Run `python check_camera.py` to diagnose.")


_failures = 0


def read_frame(cap):
    """Next mirrored frame, or None. Raises if the camera keeps failing (instead of looping silently)."""
    global _failures
    ok, frame = cap.read()
    if not ok:
        _failures += 1
        if _failures > 100:
            raise RuntimeError("Camera stopped returning frames.")
        return None
    _failures = 0
    return cv2.flip(frame, 1)

"""Liveness cues: blink detection (eye aspect ratio) and a texture check."""
import cv2
import numpy as np
import config

# MediaPipe face-mesh landmark indices, ordered p1..p6 around each eye
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]


def eye_aspect_ratio(pts):
    p1, p2, p3, p4, p5, p6 = pts
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) /
                 (2.0 * np.linalg.norm(p1 - p4) + 1e-9))


def texture_score(face_bgr):
    """Variance of the Laplacian of the aligned face crop. Flat, blurred or re-photographed
    faces have less fine detail, so a LOW score is suspicious."""
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class EyeTracker:
    """MediaPipe FaceLandmarker (Tasks API) -> mean eye aspect ratio for one frame."""
    def __init__(self, model_path=None):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        model_path = model_path or config.LANDMARKER_PATH
        if not model_path.exists():
            raise FileNotFoundError(f"{model_path} not found. Run: python download_models.py")
        self._mp = mp
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE, num_faces=1)
        self._lm = vision.FaceLandmarker.create_from_options(opts)

    def ear(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self._lm.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb))
        if not res.face_landmarks:
            return None
        lm = res.face_landmarks[0]
        pt = lambda i: np.array([lm[i].x * w, lm[i].y * h])
        left = eye_aspect_ratio([pt(i) for i in LEFT_EYE])
        right = eye_aspect_ratio([pt(i) for i in RIGHT_EYE])
        return (left + right) / 2.0


class BlinkCounter:
    """A blink = EAR below threshold for >= EAR_CONSEC_FRAMES frames, then recovery."""
    def __init__(self, thr=None, consec=None):
        self.thr = thr if thr is not None else config.EAR_BLINK_THRESHOLD
        self.consec = consec if consec is not None else config.EAR_CONSEC_FRAMES
        self.closed = 0
        self.blinks = 0

    def update(self, ear):
        """Feed one EAR value; returns True on the frame a blink completes."""
        if ear is None:
            return False
        if ear < self.thr:
            self.closed += 1
            return False
        blinked = self.closed >= self.consec
        self.closed = 0
        if blinked:
            self.blinks += 1
        return blinked

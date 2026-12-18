"""Central configuration. Thresholds are STARTING POINTS: calibrate them for your
camera and lighting (see README, section 'Calibrate thresholds'). Values found by
calibration can be put in thresholds.json, which overrides the defaults below."""
import json
from pathlib import Path

BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "data" / "face_auth.db"
MODEL_DIR = BASE_DIR / "models"
LANDMARKER_PATH = MODEL_DIR / "face_landmarker.task"
TRIALS_CSV = BASE_DIR / "data" / "trials.csv"

CAMERA_INDEX = 0
FRAME_W, FRAME_H = 640, 480
FACE_SIZE = 160                 # aligned crop size fed to FaceNet
MIN_FACE_PROB = 0.90            # MTCNN detection confidence

# --- thresholds (defaults; override in thresholds.json) ---
MATCH_THRESHOLD = 0.90          # Euclidean distance cut-off (tau)
EAR_BLINK_THRESHOLD = 0.21      # eye aspect ratio below this = eye closed
EAR_CONSEC_FRAMES = 2           # frames the eye must stay closed to count as a blink
TEXTURE_VAR_THRESHOLD = 50.0    # Laplacian variance below this = flat/blurred (replay artefact)

CAPTURE_WINDOW_SEC = 5.0        # liveness window per attempt
ENROLL_FRAMES = 10              # embeddings averaged at enrolment
MIN_FRAMES_FOR_DECISION = 8     # face frames needed before an early decision

_override = BASE_DIR / "thresholds.json"
if _override.exists():
    globals().update({k: v for k, v in json.loads(_override.read_text()).items()
                      if k in ("MATCH_THRESHOLD", "EAR_BLINK_THRESHOLD",
                               "EAR_CONSEC_FRAMES", "TEXTURE_VAR_THRESHOLD")})

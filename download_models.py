"""Download the model files once (needs internet): MediaPipe face landmarker + FaceNet weights."""
import urllib.request
import config

URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
       "face_landmarker/float16/1/face_landmarker.task")

config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
if config.LANDMARKER_PATH.exists():
    print("face_landmarker.task already present")
else:
    print("Downloading face_landmarker.task ...")
    urllib.request.urlretrieve(URL, config.LANDMARKER_PATH)
print("Fetching FaceNet (VGGFace2) and MTCNN weights ...")
from face_utils import FaceEngine
FaceEngine()
print("All models ready.")

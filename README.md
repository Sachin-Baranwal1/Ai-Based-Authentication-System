# AI-Driven Secure Authentication: Face Recognition + Liveness Detection

Two independent gates must both open before access is granted:

1. **Identity gate**: MTCNN detects and aligns the face, a PyTorch FaceNet (Inception-ResNet-v1,
   VGGFace2 weights) embeds it, and the Euclidean distance to the enrolled template must be below a threshold.
2. **Liveness gate**: a blink must be seen (eye aspect ratio from MediaPipe landmarks) **and** the face
   texture (variance of the Laplacian) must not look flat or re-photographed.

```
camera -> detect + align (MTCNN) -+-> FaceNet embedding -> distance to templates (SQLite) -+
                                  |                                                       +-> decision fusion -> GRANTED / DENIED
                                  +-> liveness: blink (EAR) + texture ----------------------+
```

## Setup (Python 3.10 or 3.11, a webcam)
```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python download_models.py                            # once, needs internet
```

## Use
```bash
python main.py enroll alice          # look at the camera; 10 samples are averaged
python main.py auth --mode C         # one attempt. Modes: A face only, B +blink, C full pipeline
python main.py demo                  # live A/B/C comparison, best for a presentation
python main.py list | log | delete alice
```

## 5-minute presentation script
1. Show the architecture diagram above, then `python main.py list`.
2. `python main.py demo`, then look at the camera and blink: **A, B and C all say GRANTED**.
3. Hold a **printed photo** of the enrolled person up to the camera: **A says GRANTED, B and C say DENIED** (no blink).
4. Play a **video of the person on a phone** (they blink): **A and B can say GRANTED, C should say DENIED** (screen texture). This is the hardest case; a high-resolution screen may still fool it, which the paper lists as a limitation. Tell the audience this honestly.
5. `python main.py log` shows every attempt in the SQLite `auth_log` table.
6. Show the paper's results table (from your own measurements), and the template-protection discussion.

Practise steps 3 and 4 beforehand: they depend on your camera, lighting and screen, and may need threshold tuning.

## Calibrate thresholds (do this before the demo)
The defaults in `config.py` are starting points. The demo overlay shows live distance, EAR and texture values.
- `MATCH_THRESHOLD`: try values between 0.7 and 1.1 so you are accepted and a different person is rejected.
- `EAR_BLINK_THRESHOLD`: should sit between your open-eye and closed-eye EAR.
- `TEXTURE_VAR_THRESHOLD`: your live face score must be above it, and a photo or screen below it.

For a proper measurement, record labelled trials and compute the metrics used in the paper:
```bash
python collect_trials.py --subject s01 --split calib --kind genuine --claimed alice --n 20   # also: print, replay, impostor
python evaluate.py data/trials.csv     # picks tau on calib, reports FAR/FRR/APCER/BPCER/ACER on test
```
Put the resulting values in `thresholds.json`, e.g. `{"MATCH_THRESHOLD": 0.9}`; they override `config.py`.

## Files
| File | Purpose |
|---|---|
| `config.py` | paths, thresholds, window lengths |
| `face_utils.py` | MTCNN detection, eye-based alignment, FaceNet embedding, camera helpers |
| `liveness.py` | eye aspect ratio, blink counter, texture score, MediaPipe eye tracker |
| `database.py` | SQLite: `users` (templates) and `auth_log` |
| `enroll.py`, `authenticate.py`, `demo.py` | enrolment, one attempt with decision fusion, live demo |
| `collect_trials.py`, `evaluate.py` | record labelled trials, compute ISO/IEC 30107-3 metrics |
| `tests/test_core.py` | tests that need no webcam |

## What was and was not tested
Tested (no webcam needed): EAR maths, blink counter, texture score, database, decision-fusion truth table,
alignment, FaceNet weight loading and embedding, and the metrics script.
**Not tested here**: live webcam capture, the MediaPipe eye tracker (its model file must be downloaded on your
machine), and end-to-end accuracy. Run through the demo script once on your own machine before presenting.

## Notes
- This FaceNet implementation outputs **512-dimensional** embeddings (`facenet-pytorch`). The paper text says 128.
  Make sure the paper and the code you show agree.
- Stored templates are plain embeddings in a SQLite file. Encrypt the file for real use (see the paper's security section).
- Get consent from anyone you enrol, and delete their data when you are done.

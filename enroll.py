"""Enrolment: capture several aligned faces, average their embeddings, store the template."""
import time
import cv2
import numpy as np
import config
from authenticate import put_lines, draw_box, mean_embedding
from face_utils import read_frame


def enroll(engine, cap, db, name, show=True):
    embs, last = [], 0.0
    while len(embs) < config.ENROLL_FRAMES:
        frame = read_frame(cap)
        if frame is None:
            continue
        det, face, emb = engine.process(frame)
        if det is not None and time.time() - last > 0.3:      # space samples out a little
            embs.append(emb)
            last = time.time()
        if show:
            draw_box(frame, det)
            put_lines(frame, [f"Enrolling '{name}': {len(embs)}/{config.ENROLL_FRAMES}",
                              "Look at the camera, turn slightly between samples. ESC = cancel"])
            cv2.imshow("Face authentication", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                return False
    db.add_user(name, mean_embedding(embs))
    return True

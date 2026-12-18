"""Record labelled trials to data/trials.csv for evaluate.py (APCER/BPCER/ACER, FAR/FRR).

Examples (each trial starts when you press SPACE):
  python collect_trials.py --subject s01 --split calib --kind genuine  --claimed alice --n 20
  python collect_trials.py --subject s01 --split calib --kind print    --claimed alice --n 20
  python collect_trials.py --subject s01 --split calib --kind replay   --claimed alice --n 20
  python collect_trials.py --subject s09 --split test  --kind impostor --claimed alice --n 20
kind: genuine | impostor | print | replay.  Keep calib and test SUBJECTS disjoint.
"""
import argparse
import csv
import cv2
import config
from authenticate import run_attempt, put_lines
from database import Database
from face_utils import FaceEngine, open_camera, read_frame
from liveness import EyeTracker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True)
    ap.add_argument("--split", choices=["calib", "test"], required=True)
    ap.add_argument("--kind", choices=["genuine", "impostor", "print", "replay"], required=True)
    ap.add_argument("--claimed", required=True, help="enrolled user being claimed/attacked")
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()

    db, engine, eyes, cap = Database(), FaceEngine(), EyeTracker(), open_camera()
    if db.get_user(a.claimed) is None:
        raise SystemExit(f"'{a.claimed}' is not enrolled.")
    new = not config.TRIALS_CSV.exists()
    with open(config.TRIALS_CSV, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["subject", "split", "kind", "distance", "blink_ok", "texture_ok"])
        done = 0
        while done < a.n:
            while True:                                   # wait for SPACE
                frame = read_frame(cap)
                put_lines(frame, [f"{a.kind} trial {done + 1}/{a.n}  subject={a.subject}",
                                  "Press SPACE to start, ESC to stop"])
                cv2.imshow("Face authentication", frame)
                k = cv2.waitKey(1) & 0xFF
                if k == 27:
                    return
                if k == 32:
                    break
            # early_exit=False: measure over the whole window, same for every trial
            r = run_attempt(engine, eyes, cap, db, claimed=a.claimed, show=True,
                            early_exit=False, title=a.kind)
            if r is None:
                return
            if not r["face_found"]:
                print("No face found - trial not recorded, try again.")
                continue
            w.writerow([a.subject, a.split, a.kind, f"{r['distance']:.4f}",
                        int(r["blink_ok"]), int(r["texture_ok"])])
            f.flush()
            done += 1
            print(f"trial {done}: dist={r['distance']:.3f} blink={r['blink_ok']} texture={r['texture']:.0f}")
    print(f"Saved to {config.TRIALS_CSV}")


if __name__ == "__main__":
    main()

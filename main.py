"""Command-line entry point.

  python main.py enroll alice        enrol a user
  python main.py auth [--mode C]     one authentication attempt (A face only, B +blink, C full)
  python main.py demo                live A/B/C comparison (best for presentations)
  python main.py list | log | delete alice
"""
import argparse
import cv2
from database import Database


def main():
    ap = argparse.ArgumentParser(description="Face + liveness authentication")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("enroll").add_argument("name")
    a_auth = sub.add_parser("auth")
    a_auth.add_argument("--mode", choices=["A", "B", "C"], default="C")
    sub.add_parser("demo")
    sub.add_parser("list")
    sub.add_parser("log")
    sub.add_parser("delete").add_argument("name")
    args = ap.parse_args()
    db = Database()

    if args.cmd == "list":
        for u in db.users():
            print(f"{u['user_id']:>3}  {u['name']:<20} enrolled {u['created_at']}")
        return
    if args.cmd == "log":
        for row in db.recent_log(15):
            print(" | ".join(str(x) for x in row))
        return
    if args.cmd == "delete":
        print("deleted" if db.delete_user(args.name) else "no such user")
        return

    from face_utils import FaceEngine, open_camera
    engine, cap = FaceEngine(), open_camera()
    try:
        if args.cmd == "enroll":
            from enroll import enroll
            print("Enrolled." if enroll(engine, cap, db, args.name) else "Cancelled.")
        else:
            from liveness import EyeTracker
            eyes = EyeTracker()
            if args.cmd == "auth":
                from authenticate import authenticate, MODES
                r = authenticate(engine, eyes, cap, db, mode=args.mode)
                if r is None:
                    print("Cancelled.")
                elif not r["face_found"]:
                    print("DENIED: no face found.")
                else:
                    who = r["user"]["name"] if r["user"] else "-"
                    print(f"mode {args.mode} ({MODES[args.mode]}): "
                          f"{'ACCESS GRANTED' if r['granted'] else 'ACCESS DENIED'}\n"
                          f"  nearest user: {who}  distance: {r['distance']:.3f}  match: {r['match_ok']}\n"
                          f"  blinks: {r['blinks']}  texture: {r['texture']:.0f}  "
                          f"blink_ok: {r['blink_ok']}  texture_ok: {r['texture_ok']}")
            else:
                from demo import run_demo
                run_demo(engine, eyes, cap, db)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

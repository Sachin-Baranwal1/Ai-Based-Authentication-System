"""Quick camera diagnosis: python check_camera.py   (press q to close the window)"""
import sys
import time
import cv2
import config

backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
for index in (config.CAMERA_INDEX, 0, 1, 2):
    cap = cv2.VideoCapture(index, backend)
    ok, frame = cap.read() if cap.isOpened() else (False, None)
    print(f"camera index {index}: opened={cap.isOpened()}  frame={'yes' if ok else 'NO'}")
    if ok:
        print("Showing live video for 10 s (press q to close). If no window appears, look in the taskbar.")
        t0, n = time.time(), 0
        while time.time() - t0 < 10:
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            cv2.imshow("camera check", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        print(f"~{n / max(time.time() - t0, 1e-6):.0f} frames/s. Use CAMERA_INDEX = {index} in config.py.")
        cap.release()
        cv2.destroyAllWindows()
        break
    cap.release()
else:
    print("No working camera found.")

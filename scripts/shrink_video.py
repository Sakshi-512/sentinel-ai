"""Shrink a video (for GitHub's 100 MB file limit and faster demos):
   python scripts/shrink_video.py input.mp4 output.mp4 [width=1280]
Uses OpenCV only (no ffmpeg needed). Audio is dropped, which is fine for this project."""
import sys

import cv2


def main(src, dst, width=1280):
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    w, h = int(cap.get(3)), int(cap.get(4))
    nw, nh = width, int(width * h / w) // 2 * 2
    out = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (nw, nh))
    n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.write(cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA))
        n += 1
    out.release()
    print(f"wrote {dst}: {n} frames at {nw}x{nh}, {fps:.1f} fps")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1280)

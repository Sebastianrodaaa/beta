import argparse
import os
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .pipeline import run


def main():
    ap = argparse.ArgumentParser(prog="python -m beta", description="Highlight the next hand/foot hold on a climbing video.")
    ap.add_argument("video")
    ap.add_argument("-o", "--out", default="out/beta.mp4")
    ap.add_argument("--tracker", choices=["lk", "tapir"], default="lk")
    ap.add_argument("--tapir-checkpoint", default="models/causal_bootstapir_checkpoint.pt")
    ap.add_argument("--hand-model", default="models/hand_landmarker.task")
    ap.add_argument("--policy", choices=["jev", "heuristic"], default="jev")
    ap.add_argument("--jev-url", default="http://127.0.0.1:8088")
    ap.add_argument("--image", action="store_true", help="send the frame to OpenJev with the text state")
    ap.add_argument("--mode", choices=["async", "sync"], default="async",
                    help="async: never wait for JEV (live); sync: pause video per decision (offline, GPU-like timing)")
    ap.add_argument("--proc-width", type=int, default=344)
    ap.add_argument("--out-width", type=int, default=688)
    ap.add_argument("--refresh", type=float, default=2.0, help="re-ask JEV after this many seconds without a contact change")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.resolve() == Path(a.video).resolve():
        sys.exit("--out must differ from the input video")
    fd, raw = tempfile.mkstemp(suffix=".mp4", prefix=".render-", dir=out.parent)
    os.close(fd)
    raw = Path(raw)
    try:
        s = run(a.video, raw, tracker=a.tracker, tapir_checkpoint=a.tapir_checkpoint, hand_model=a.hand_model,
                policy=a.policy, jev_url=a.jev_url, send_image=a.image, mode=a.mode, proc_width=a.proc_width,
                out_width=a.out_width, refresh_s=a.refresh, max_frames=a.max_frames, log=out.with_suffix(".json"),
                show=a.show)
        if not s["frames"]:
            sys.exit(f"no frames rendered from {a.video}")
        if shutil.which("ffmpeg"):
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-crf", "23", "-movflags", "+faststart", str(out)], check=True)
        else:
            raw.replace(out)
    finally:
        raw.unlink(missing_ok=True)
    print(json.dumps({k: v for k, v in s.items() if k != "decisions"} | {"n_decisions": len(s["decisions"])}))


if __name__ == "__main__":
    main()

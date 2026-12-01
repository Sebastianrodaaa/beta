"""Video loop: perceive every frame, ask JEV on contact events, draw highlights."""
import json
import time
from pathlib import Path

import cv2
import numpy as np

from . import overlay
from .hands import HandDetector, on_hold
from .holds import segment
from .jev import AsyncDecider, HeuristicPolicy, JevPolicy, Scene
from .tracker import HoldTracker, LKBackend, TapirBackend


def make_tracker(kind, checkpoint=None):
    if kind == "tapir":
        return HoldTracker(TapirBackend(checkpoint))
    return HoldTracker(LKBackend())


def make_policy(kind, url, send_image):
    return HeuristicPolicy() if kind == "heuristic" else JevPolicy(url, send_image=send_image)


def run(video, out, *, tracker="lk", tapir_checkpoint=None, hand_model="models/hand_landmarker.task",
        policy="jev", jev_url="http://127.0.0.1:8088", send_image=False, mode="async",
        proc_width=344, out_width=688, refresh_s=2.0, stale_s=0.7, max_frames=None, log=None, show=False):
    """Process `video`; mode "async" never waits for JEV, "sync" pauses the video until each decision lands."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    pw, ph = proc_width, int(round(H * proc_width / W))
    ow, oh = out_width, int(round(H * out_width / W))
    scale = ow / pw
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh)) if out else None
    if writer is not None and not writer.isOpened():
        raise RuntimeError(f"cannot open video writer for {out}")
    trk = make_tracker(tracker, tapir_checkpoint)
    hands_det = HandDetector(hand_model, fps=fps)
    decider = AsyncDecider(make_policy(policy, jev_url, send_image))
    decision, asked_at, asked_contacts, pending_since = None, -10 ** 9, None, None
    events, i, t0, perceive_ms = [], 0, time.time(), []
    while max_frames is None or i < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        ts = time.time()
        proc = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA)
        holds = segment(proc)
        matched = trk.step(proc, holds)
        hands = hands_det.detect(proc)
        contacts = {}
        for hd in hands:
            for t in matched:
                if on_hold(hd, t.mask):
                    contacts[hd.side] = t.id
                    t.touched.add(hd.side)
                    break
        perceive_ms.append((time.time() - ts) * 1000)

        new = decider.poll()
        if new is not None:
            decision = new
            events.append({"frame": i, "asked_frame": new.frame, "latency_s": round(new.latency, 2), "source": new.source,
                           "hand": new.hand, "foot": new.foot, "confidence": round(new.confidence, 3),
                           "top": sorted(new.probabilities.items(), key=lambda kv: -kv[1])[:5]})
        lost = decision is not None and any(m is not None and (m[1] not in trk.tracks or i - trk.tracks[m[1]].last_seen > stale_s * fps)
                                            for m in (decision.hand, decision.foot))
        reached = decision is not None and decision.hand is not None and contacts.get(decision.hand[0].split()[0]) == decision.hand[1]
        due = contacts != asked_contacts or reached or lost or (i - asked_at) > refresh_s * fps
        if matched and due:
            scene = Scene(i, (pw, ph), [(t.id, float(t.pos[0]), float(t.pos[1]), t.area, bool(t.touched)) for t in matched],
                          {hd.side: (float(hd.palm[0]), float(hd.palm[1]), contacts.get(hd.side)) for hd in hands},
                          image=proc if send_image else None)
            if decider.submit(scene):
                asked_at, asked_contacts, pending_since = i, dict(contacts), time.time()
                if mode == "sync":
                    new = decider.wait()
                    if new is not None:
                        decision = new
                        events.append({"frame": i, "asked_frame": new.frame, "latency_s": round(new.latency, 2),
                                       "source": new.source, "hand": new.hand, "foot": new.foot,
                                       "confidence": round(new.confidence, 3),
                                       "top": sorted(new.probabilities.items(), key=lambda kv: -kv[1])[:5]})

        if writer is not None or show:
            img = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
            if decision is None:
                status = f"{policy.upper()} thinking..." if decider.busy.is_set() else "looking for blue holds"
            else:
                age = (i - decision.frame) / fps
                status = (f"{decision.source.upper()} move from {age:.1f}s ago, conf {decision.confidence:.2f}"
                          + (f", {decision.latency:.0f}s CPU" if decision.latency >= 1 else ""))
            overlay.draw(img, scale, trk.tracks, matched, hands, contacts, decision, status)
            if writer is not None:
                writer.write(img)
            if show:
                cv2.imshow("beta", img)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
        i += 1
    if writer is not None:
        writer.release()
    hands_det.close()
    summary = {"frames": i, "fps": fps, "wall_s": round(time.time() - t0, 1),
               "perception_ms_mean": round(float(np.mean(perceive_ms)), 1) if perceive_ms else None,
               "decisions": events, "errors": decider.errors, "tracker": tracker, "policy": policy, "mode": mode}
    if log:
        Path(log).write_text(json.dumps(summary, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    return summary

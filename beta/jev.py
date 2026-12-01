"""JEV (OpenJev System 1) policy: picks the next hand and foot hold.

The compiler turns the tracked scene into a short text state and one `choice`
question whose options are moves such as "right hand -> H7". OpenJev scores
every option in a single forward pass (no generated tokens), so the answer is
a probability per move. The best hand move and the best foot move are shown.
"""
import base64
import queue
import threading
import time
from dataclasses import dataclass, field

import cv2
import httpx
import numpy as np

MAX_OPTIONS = 52
LIMBS = ("left hand", "right hand", "left foot", "right foot")
QUESTION = ("Which single move should the climber make next to keep climbing the blue route up to the top? "
            "Prefer unused blue holds higher on the wall for hands, and holds below the hands for feet.")


@dataclass
class Scene:
    frame: int
    size: tuple                                   # (w, h) of the coordinate frame
    holds: list                                   # [(id, x, y, area, used)]
    hands: dict                                   # side -> (x, y, hold_id or None)
    image: np.ndarray = None


@dataclass
class Decision:
    frame: int
    hand: tuple = None                            # (limb, hold_id, prob)
    foot: tuple = None
    probabilities: dict = field(default_factory=dict)
    confidence: float = 0.0
    latency: float = 0.0
    source: str = "jev"


def _size(area):
    return "large" if area > 0.02 else "medium" if area > 0.006 else "small"


def _pick_holds(holds, above_y, n=12, n_above=8):
    """Keep the highest holds for hands and the nearest holds under the hands for feet."""
    above = sorted((t for t in holds if t[2] < above_y), key=lambda t: t[2])
    below = sorted((t for t in holds if t[2] >= above_y), key=lambda t: t[2] - above_y)
    keep = above[:n_above]
    keep += below[:n - len(keep)]
    keep += above[n_above:n_above + n - len(keep)]
    return sorted(keep, key=lambda t: t[2])


def compile_scene(scene):
    """Return (state, options) for one decision."""
    w, h = scene.size
    n = lambda x, y: f"({x / w:.2f}, {y / h:.2f})"
    lines = ["Indoor bouldering, first-person view from the climber's glasses. Route: blue holds only.",
             "x 0 = left, 1 = right; y 0 = top, 1 = bottom. Lower y is higher on the wall."]
    for side in ("left", "right"):
        hd = scene.hands.get(side)
        if hd is None:
            lines.append(f"{side.capitalize()} hand: not in view.")
        else:
            on = f"on H{hd[2]}" if hd[2] is not None else "not on a blue hold"
            lines.append(f"{side.capitalize()} hand: {on} at {n(hd[0], hd[1])}.")
    lines.append("Feet: usually below the view; foot holds are blue holds under the hands.")
    lines.append("Blue holds in view:")
    ref = [v for v in scene.hands.values() if v is not None]
    hy = np.mean([v[1] for v in ref]) if ref else h * 0.6
    holds = _pick_holds(scene.holds, hy - 0.05 * h)
    for hid, x, y, area, used in holds:
        rel = "above the hands" if y < hy - 0.05 * h else "below the hands" if y > hy + 0.05 * h else "level with the hands"
        held = [s for s, v in scene.hands.items() if v is not None and v[2] == hid]
        tag = f"held by {' and '.join(held)} hand" if held else ("used before" if used else "unused")
        lines.append(f"- H{hid} {n(x, y)} {_size(area)}, {rel}, {tag}")
    options = []
    for hid, x, y, *_ in holds:
        for side in ("left", "right"):
            if scene.hands.get(side) is None or scene.hands[side][2] != hid:
                options.append(f"{side} hand -> H{hid}")
        if y > hy - 0.05 * h:
            options += [f"left foot -> H{hid}", f"right foot -> H{hid}"]
    return "\n".join(lines), options[:MAX_OPTIONS]


def parse_option(opt):
    limb, hold = opt.split(" -> ")
    return limb, int(hold[1:])


def to_decision(frame, probs, confidence, latency, source="jev"):
    d = Decision(frame, probabilities=probs, confidence=confidence, latency=latency, source=source)
    ranked = sorted(probs.items(), key=lambda kv: -kv[1])
    for opt, p in ranked:
        limb, hid = parse_option(opt)
        if limb.endswith("hand") and d.hand is None:
            d.hand = (limb, hid, p)
    for opt, p in ranked:
        limb, hid = parse_option(opt)
        if limb.endswith("foot") and (d.hand is None or hid != d.hand[1]):
            d.foot = (limb, hid, p)
            break
    return d


def jpeg_data_url(bgr, max_side=448):
    s = max_side / max(bgr.shape[:2])
    im = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else bgr
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


class JevPolicy:
    """Client for llama.cpp `/v1/systemone` serving OpenJev."""

    def __init__(self, url="http://127.0.0.1:8088", send_image=False, timeout=600.0, transport=None):
        self.url = url.rstrip("/") + "/v1/systemone"
        self.send_image = send_image
        self.http = httpx.Client(timeout=timeout, transport=transport)

    def decide(self, scene):
        state, options = compile_scene(scene)
        if not options:
            return None
        body = {"state": state, "questions": {"move": {"type": "choice", "instructions": QUESTION,
                                                         "criteria": {o: None for o in options}}}}
        if self.send_image and scene.image is not None:
            body["images"] = [jpeg_data_url(scene.image)]
        t = time.time()
        r = self.http.post(self.url, json=body)
        r.raise_for_status()
        ans = r.json()["answers"]["move"]
        return to_decision(scene.frame, ans["probabilities"], ans["confidence"], time.time() - t)


class HeuristicPolicy:
    """Reach-based baseline used without a JEV server: nearest unused hold above / below."""

    def decide(self, scene):
        state, options = compile_scene(scene)
        if not options:
            return None
        w, h = scene.size
        pos = {hid: (x, y, used) for hid, x, y, _, used in scene.holds}
        hands = {s: v for s, v in scene.hands.items() if v is not None}
        cx, cy = (np.mean([v[0] for v in hands.values()]), np.mean([v[1] for v in hands.values()])) if hands else (w / 2, h * 0.6)
        scores = {}
        for opt in options:
            limb, hid = parse_option(opt)
            x, y, used = pos[hid]
            side = limb.split()[0]
            ox, oy = (hands[side][0], hands[side][1]) if side in hands and limb.endswith("hand") else (cx, cy)
            reach = np.hypot((x - ox) / w, (y - oy) / h)
            up = (oy - y) / h
            s = (3 * up - abs(reach - 0.3)) if limb.endswith("hand") else (-abs((y - cy) / h - 0.3) - 0.5 * abs(x - cx) / w)
            s -= 0.5 * used
            s += 0.2 * ((x < cx) == (side == "left"))
            scores[opt] = s
        v = np.array(list(scores.values()))
        p = np.exp((v - v.max()) * 8)
        p /= p.sum()
        probs = dict(zip(scores, p.tolist()))
        return to_decision(scene.frame, probs, float(p.max()), 0.0, source="heuristic")


class AsyncDecider:
    """Runs a policy in a background thread so the video loop never blocks.

    `submit()` drops the scene if a decision is already running; `poll()`
    returns the newest finished decision, if any.
    """

    def __init__(self, policy):
        self.policy = policy
        self.inbox = queue.Queue(maxsize=1)
        self.outbox = queue.Queue()
        self.busy = threading.Event()
        self.errors = []
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, scene):
        if self.busy.is_set():
            return False
        self.busy.set()
        self.inbox.put(scene)
        return True

    def poll(self):
        out = None
        while not self.outbox.empty():
            out = self.outbox.get()
        return out

    def wait(self):
        while self.busy.is_set():
            time.sleep(0.01)
        return self.poll()

    def _run(self):
        while True:
            scene = self.inbox.get()
            try:
                d = self.policy.decide(scene)
                if d is not None:
                    self.outbox.put(d)
            except Exception as e:  # keep the video running if the server fails
                self.errors.append(repr(e))
            finally:
                self.busy.clear()

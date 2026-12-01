import json

import cv2
import httpx
import numpy as np

from beta.hands import Hand, on_hold
from beta.holds import segment
from beta.jev import HeuristicPolicy, JevPolicy, Scene, compile_scene, parse_option
from beta.tracker import HoldTracker, LKBackend

BLUE = (220, 120, 30)  # BGR


def wall(offset=(0, 0)):
    rng = np.random.default_rng(0)
    img = (rng.integers(60, 110, (240, 180, 3))).astype(np.uint8)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    ox, oy = offset
    cv2.circle(img, (50 + ox, 60 + oy), 14, BLUE, -1)
    cv2.ellipse(img, (120 + ox, 150 + oy), (22, 12), 20, 0, 360, BLUE, -1)
    cv2.circle(img, (140 + ox, 40 + oy), 10, (40, 40, 220), -1)  # red hold, other route
    return img


def test_segment_finds_only_blue():
    holds = segment(wall())
    assert len(holds) == 2
    xs = sorted(round(h.anchor[0] / 10) for h in holds)
    assert xs == [5, 12]


def test_tracker_keeps_ids_under_camera_motion():
    trk = HoldTracker(LKBackend())
    first = {round(t.pos[0] / 10): t.id for t in trk.step(wall(), segment(wall()))}
    for k in range(1, 6):
        img = wall((2 * k, 3 * k))
        ids = {t.id for t in trk.step(img, segment(img))}
    assert ids == set(first.values())


def test_on_hold():
    holds = segment(wall())
    small = min(holds, key=lambda h: h.anchor[0])
    pts = np.tile(np.array(small.anchor, np.float32), (21, 1))
    assert on_hold(Hand("left", pts, 1.0), small.mask)
    assert not on_hold(Hand("left", pts + 80, 1.0), small.mask)


def scene():
    return Scene(0, (180, 240), [(1, 50, 60, 0.01, False), (2, 120, 150, 0.01, True), (3, 90, 220, 0.03, False)],
                 {"left": (110, 155, 2), "right": None})


def test_compile_scene_options():
    state, options = compile_scene(scene())
    assert "H2" in state and "held by left hand" in state and "Right hand: not in view." in state
    assert "left hand -> H2" not in options          # already holding it
    assert "right hand -> H1" in options
    assert "left foot -> H3" in options and "left foot -> H1" not in options   # feet go low
    assert all(parse_option(o)[0] in ("left hand", "right hand", "left foot", "right foot") for o in options)


def test_jev_policy_request_and_parse():
    seen = {}

    def handler(req):
        body = json.loads(req.content)
        seen.update(body)
        opts = list(body["questions"]["move"]["criteria"])
        probs = {o: 0.0 for o in opts}
        probs["right hand -> H1"], probs["left foot -> H3"] = 0.7, 0.3
        return httpx.Response(200, json={"answers": {"move": {"type": "choice", "choice": "right hand -> H1",
                                                              "probabilities": probs, "confidence": 0.6}}})

    d = JevPolicy("http://jev", transport=httpx.MockTransport(handler)).decide(scene())
    assert seen["questions"]["move"]["type"] == "choice"
    assert d.hand == ("right hand", 1, 0.7) and d.foot == ("left foot", 3, 0.3)


def test_heuristic_reaches_up():
    d = HeuristicPolicy().decide(scene())
    assert d.hand[1] == 1
    assert abs(sum(d.probabilities.values()) - 1) < 1e-6


def test_foot_never_shares_the_hand_hold():
    from beta.jev import to_decision
    d = to_decision(0, {"right hand -> H7": 0.5, "right foot -> H7": 0.3, "left foot -> H3": 0.2}, 0.4, 0.0)
    assert d.hand[1] == 7 and d.foot == ("left foot", 3, 0.2)


def test_new_big_hold_does_not_take_a_neighbour_track():
    from beta.holds import Hold
    img = wall()
    trk = HoldTracker(LKBackend())
    small = max(segment(img), key=lambda hd: -hd.anchor[0])     # hold at x~50
    old = trk.step(img, [small])[0].id
    m = np.zeros(small.mask.shape, np.uint8)
    cv2.circle(m, (110, 60), 30, 1, -1)
    big = Hold(m, None, (110.0, 60.0), 0.5, (80, 30, 60, 60))   # large gate reaches the small hold
    got = {round(t.pos[0] / 10): t.id for t in trk.step(img, [big, small])}
    assert got[5] == old and got[11] != old


def test_footholds_survive_many_high_holds():
    holds = [(i, 10 + i, 10 + i, 0.01, False) for i in range(1, 16)]         # 15 holds above the hands
    holds += [(90, 60, 200, 0.01, False), (91, 120, 210, 0.01, False)]        # 2 under the hands
    sc = Scene(0, (180, 240), holds, {"left": (60, 150, None), "right": (120, 150, None)})
    state, options = compile_scene(sc)
    assert "left foot -> H90" in options and "right foot -> H91" in options

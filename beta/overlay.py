"""Draws the route, contacts and JEV's next-move highlights."""
import cv2
import numpy as np

HAND = (60, 230, 60)
FOOT = (0, 165, 255)
ROUTE = (255, 200, 0)
HELD = (255, 255, 255)


def _contour(track, scale):
    return (track.contour.astype(np.float32) * scale).astype(np.int32)


def _edge_arrow(img, target, colour, label):
    h, w = img.shape[:2]
    c = np.array([w / 2, h / 2])
    d = (target - c) / (np.linalg.norm(target - c) + 1e-6)
    tip = np.clip(target, [18, 52], [w - 18, h - 18])
    tail = tip - d * 60
    cv2.arrowedLine(img, tuple(int(v) for v in tail), tuple(int(v) for v in tip), colour, 6, tipLength=0.5)
    tx = int(np.clip(tail[0] - 60, 4, w - 200))
    ty = int(np.clip(tail[1] - 12, 60, h - 8))
    cv2.putText(img, label, (tx, ty), 0, 0.6, (0, 0, 0), 4)
    cv2.putText(img, label, (tx, ty), 0, 0.6, colour, 2)


def _highlight(img, track, scale, colour, label, origin):
    h, w = img.shape[:2]
    p = track.pos * scale
    inside = 0 <= p[0] < w and 0 <= p[1] < h
    if not inside:
        _edge_arrow(img, p, colour, label)
        return
    if track.contour is not None and track.visible:
        layer = img.copy()
        cv2.drawContours(layer, [_contour(track, scale)], -1, colour, -1)
        cv2.addWeighted(layer, 0.45, img, 0.55, 0, img)
        cv2.drawContours(img, [_contour(track, scale)], -1, colour, 3)
    r = int(14 + 6 * np.sin(cv2.getTickCount() / cv2.getTickFrequency() * 6))
    cv2.circle(img, (int(p[0]), int(p[1])), max(r, 10), colour, 3)
    if origin is not None and np.hypot(*(p - origin)) > 30:
        cv2.arrowedLine(img, tuple(int(v) for v in origin), (int(p[0]), int(p[1])), colour, 3, tipLength=0.06)
    cv2.putText(img, label, (int(p[0]) + 16, int(p[1]) - 16), 0, 0.8, (0, 0, 0), 5)
    cv2.putText(img, label, (int(p[0]) + 16, int(p[1]) - 16), 0, 0.8, colour, 2)


def draw(img, scale, tracks, matched, hands, contacts, decision, status):
    """Draw onto `img` in place. `scale` maps tracker coords to `img`; hands are in tracker coords."""
    h, w = img.shape[:2]
    for t in matched:
        cv2.drawContours(img, [_contour(t, scale)], -1, HELD if t.id in contacts.values() else ROUTE, 2)
        p = t.pos * scale
        cv2.putText(img, f"H{t.id}", (int(p[0]) - 12, int(p[1]) + 5), 0, 0.45, (255, 255, 255), 1)
    for hd in hands:
        for x, y in hd.points[[4, 8, 12, 16, 20]] * scale:
            cv2.circle(img, (int(x), int(y)), 3, (255, 255, 255), -1)
    if decision is not None:
        palm = {hd.side: hd.palm * scale for hd in hands}
        if decision.hand and decision.hand[1] in tracks:
            limb, hid, p = decision.hand
            side = limb.split()[0]
            _highlight(img, tracks[hid], scale, HAND, f"{side[0].upper()} HAND {p:.0%}", palm.get(side))
        if decision.foot and decision.foot[1] in tracks:
            limb, hid, p = decision.foot
            _highlight(img, tracks[hid], scale, FOOT, f"{limb.split()[0][0].upper()} FOOT {p:.0%}", None)
    cv2.rectangle(img, (0, 0), (w, 34), (0, 0, 0), -1)
    cv2.putText(img, status, (8, 23), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img

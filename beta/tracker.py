"""Persistent hold IDs across a moving first-person camera.

Each hold gets one query point at its interior anchor. A point tracker carries
the point to the next frame, and the new detections are matched to it, so a
hold keeps its ID while the head turns and the hands cover it.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Track:
    id: int
    slot: int
    pos: np.ndarray                 # (x, y) at segmentation resolution
    born: int
    last_seen: int
    area: float = 0.0
    contour: np.ndarray = None
    mask: np.ndarray = None
    visible: bool = True
    touched: set = field(default_factory=set)


class LKBackend:
    """Pyramidal Lucas-Kanade. Real time on a CPU, weaker on fast head turns."""

    def __init__(self, capacity=64):
        self.capacity = capacity
        self.prev = None
        self.pts = np.zeros((capacity, 2), np.float32)

    def predict(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        vis = np.ones(self.capacity, bool)
        if self.prev is not None:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, self.pts.reshape(-1, 1, 2), None,
                                                  winSize=(31, 31), maxLevel=4)
            vis = st.reshape(-1).astype(bool)
            self.pts = np.where(vis[:, None], nxt.reshape(-1, 2), self.pts)
        self.prev = gray
        return self.pts.copy(), vis

    def add(self, bgr, slot, xy):
        self.pts[slot] = xy

    def anchor(self, slot, xy):
        self.pts[slot] = xy


class TapirBackend:
    """Online (causal) BootsTAPIR from google-deepmind/tapnet."""

    def __init__(self, checkpoint, capacity=64, size=256, threads=None):
        import torch
        from tapnet.torch import tapir_model
        self.torch = torch
        torch.set_grad_enabled(False)
        if threads:
            torch.set_num_threads(threads)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = tapir_model.TAPIR(pyramid_level=1, use_casual_conv=True)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        self.model = model.to(self.device).eval()
        self.capacity, self.size = capacity, size
        self.query = None
        self.state = None
        self.grids = None
        self.frame = None
        self.scale = None

    def _prep(self, bgr):
        h, w = bgr.shape[:2]
        self.scale = np.array([self.size / w, self.size / h], np.float32)
        rgb = cv2.cvtColor(cv2.resize(bgr, (self.size, self.size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        t = self.torch.from_numpy(rgb).to(self.device).float()[None, None]
        return t / 255 * 2 - 1

    def _query_features(self, slots, xys):
        torch = self.torch
        q = np.zeros((len(slots), 3), np.float32)
        q[:, 1] = xys[:, 1] * self.scale[1]
        q[:, 2] = xys[:, 0] * self.scale[0]
        return self.model.get_query_features(self.frame, is_training=False,
                                             query_points=torch.from_numpy(q).to(self.device)[None],
                                             feature_grids=self.grids)

    def predict(self, bgr):
        torch = self.torch
        self.frame = self._prep(bgr)
        self.grids = self.model.get_feature_grids(self.frame, is_training=False)
        if self.query is None:
            self.query = self._query_features(np.arange(self.capacity), np.zeros((self.capacity, 2), np.float32))
            self.state = self.model.construct_initial_causal_state(self.capacity, len(self.query.resolutions) - 1)
            self.state = [{k: v.to(self.device) for k, v in s.items()} for s in self.state]
        out = self.model.estimate_trajectories(self.frame.shape[-3:-1], is_training=False, feature_grids=self.grids,
                                               query_features=self.query, query_points_in_video=None,
                                               query_chunk_size=64, causal_context=self.state, get_causal_context=True)
        self.state = out["causal_context"]
        tracks = out["tracks"][-1][0, :, 0].cpu().numpy() / self.scale        # (x, y)
        occ = out["occlusion"][-1][0, :, 0]
        unc = out["expected_dist"][-1][0, :, 0]
        vis = ((1 - torch.sigmoid(occ)) * (1 - torch.sigmoid(unc)) > 0.5).cpu().numpy()
        return tracks.astype(np.float32), vis

    def add(self, bgr, slot, xy):
        new = self._query_features(np.array([slot]), np.asarray(xy, np.float32)[None])
        self.query, self.state = self.model.update_query_features(self.query, new, np.array([slot]), self.state)

    def anchor(self, slot, xy):
        pass


class HoldTracker:
    def __init__(self, backend, max_missing=150, reanchor_px=6.0):
        self.backend = backend
        self.tracks = {}
        self.free = list(range(backend.capacity))
        self.next_id = 1
        self.max_missing = max_missing
        self.reanchor_px = reanchor_px
        self.frame = 0

    def step(self, bgr, holds):
        """Advance one frame; returns the tracks matched to a hold in this frame."""
        h, w = bgr.shape[:2]
        pts, vis = self.backend.predict(bgr)
        for t in self.tracks.values():
            t.pos = pts[t.slot]
            t.visible = bool(vis[t.slot]) and 0 <= t.pos[0] < w and 0 <= t.pos[1] < h
        matched, used = [], set()
        live = [t for t in self.tracks.values() if t.visible]
        inside = {}  # track id -> index of the hold whose mask holds its point
        for k, hold in enumerate(holds):
            for t in live:
                if t.id not in inside and hold.mask[int(t.pos[1]), int(t.pos[0])] > 0:
                    inside[t.id] = k
        for k, hold in enumerate(holds):
            best, best_d = None, None
            gate = np.sqrt(hold.area * h * w) * 0.75
            for t in live:
                if t.id in used or t.id not in self.tracks or inside.get(t.id, k) != k:
                    continue
                d = float(np.hypot(t.pos[0] - hold.anchor[0], t.pos[1] - hold.anchor[1]))
                if (t.id in inside or d < gate) and (best_d is None or d < best_d):
                    best, best_d = t, d
            if best is None:
                if not self.free:
                    self._drop_oldest()
                best = Track(self.next_id, self.free.pop(0), np.array(hold.anchor, np.float32), self.frame, self.frame)
                self.next_id += 1
                self.backend.add(bgr, best.slot, hold.anchor)
                self.tracks[best.id] = best
            elif best_d > self.reanchor_px and hold.mask[int(best.pos[1]), int(best.pos[0])] == 0:
                self.backend.add(bgr, best.slot, hold.anchor)
            else:
                self.backend.anchor(best.slot, hold.anchor)
            best.pos = np.array(hold.anchor, np.float32)
            best.last_seen, best.area, best.contour, best.mask, best.visible = self.frame, hold.area, hold.contour, hold.mask, True
            used.add(best.id)
            matched.append(best)
        for t in list(self.tracks.values()):
            if self.frame - t.last_seen > self.max_missing:
                self._drop(t)
        self.frame += 1
        return matched

    def _drop(self, t):
        self.free.append(t.slot)
        del self.tracks[t.id]

    def _drop_oldest(self):
        self._drop(min(self.tracks.values(), key=lambda t: t.last_seen))

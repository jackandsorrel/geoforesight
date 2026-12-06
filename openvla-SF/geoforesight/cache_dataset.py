"""Storage format + memory-mapped reader for the offline VGGT cache.

Cache layout on disk (one directory per suite and per episode)::

    <root>/<suite>/<task_name>__demo_<i>/{F.npy,P.npy,F_scale.npy,meta.json}
    <root>/<suite>/index.json
    <root>/<suite>/rlds_index.json   # built by build_rlds_index.py

Each episode contains:
    F.npy       [T,V,G,G,2048] aggregator patch features (int8 or fp16)
    P.npy       [T,V,G,G,3] pooled world-point maps (fp16)
    F_scale.npy [T,V] per-frame dequantization scale (int8 only)
    meta.json   episode geometry, source HDF5/demo, and extraction settings

Episodes come from regenerated ``*_no_noops`` HDF5 files, so frame t corresponds
1:1 to an RLDS step. The training reader memory-maps episodes and only reads the
requested current/future frames; it never dequantizes a whole episode per sample.
"""

import json
import os
import shutil
from collections import OrderedDict

import numpy as np

FEATURE_DIM = 2048
VIEWS = ("agentview", "wrist")


def quantize_int8(F: np.ndarray):
    """Per-(frame, view) symmetric int8 quantization. F: [T,V,G,G,D] float."""
    t, v = F.shape[:2]
    flat = F.reshape(t, v, -1)
    scale = np.abs(flat).max(axis=-1) / 127.0
    scale = np.maximum(scale, 1e-8).astype(np.float32)
    q = np.clip(np.round(flat / scale[..., None]), -127, 127).astype(np.int8)
    return q.reshape(F.shape), scale


def dequantize_int8(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    t, v = q.shape[:2]
    flat = q.reshape(t, v, -1).astype(np.float32) * scale[..., None]
    return flat.reshape(q.shape)


def save_episode(path: str, F: np.ndarray, P: np.ndarray, meta: dict, dtype: str = "int8"):
    """Atomically save one episode directory; ``path`` has no file extension."""
    tmp = path + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    meta = dict(meta, dtype=dtype)
    if dtype == "int8":
        q, scale = quantize_int8(F.astype(np.float32))
        np.save(os.path.join(tmp, "F.npy"), q)
        np.save(os.path.join(tmp, "F_scale.npy"), scale)
    elif dtype == "fp16":
        np.save(os.path.join(tmp, "F.npy"), F.astype(np.float16))
    else:
        raise ValueError(f"unknown cache dtype: {dtype}")
    np.save(os.path.join(tmp, "P.npy"), P.astype(np.float16))
    with open(os.path.join(tmp, "meta.json"), "w") as f:
        json.dump(meta, f)
    os.replace(tmp, path)


def _read_meta(path: str):
    with open(os.path.join(path, "meta.json")) as f:
        return json.load(f)


def load_episode(path: str):
    """Load a full episode for validation (not used by the training hot path)."""
    meta = _read_meta(path)
    q = np.load(os.path.join(path, "F.npy"))
    F = dequantize_int8(q, np.load(os.path.join(path, "F_scale.npy"))) if meta["dtype"] == "int8" else q.astype(np.float32)
    P = np.load(os.path.join(path, "P.npy")).astype(np.float32)
    return F, P, meta


class _MmapEpisode:
    def __init__(self, path: str):
        self.path = path
        self.meta = _read_meta(path)
        self.F = np.load(os.path.join(path, "F.npy"), mmap_mode="r")
        self.P = np.load(os.path.join(path, "P.npy"), mmap_mode="r")
        scale_path = os.path.join(path, "F_scale.npy")
        self.scale = np.load(scale_path, mmap_mode="r") if self.meta["dtype"] == "int8" else None

    def feature(self, i: int):
        """Read and dequantize one [V,G,G,D] frame."""
        f = np.asarray(self.F[i], dtype=np.float32)
        if self.scale is not None:
            f *= np.asarray(self.scale[i], dtype=np.float32)[:, None, None, None]
        return f

    def points(self, i: int):
        return np.asarray(self.P[i], dtype=np.float32)


class VggtCache:
    """Random-access, memory-mapped reader over an extracted cache."""

    def __init__(self, root: str, max_open_episodes: int = 64):
        self.root = root
        self.max_open_episodes = max_open_episodes
        self._index = {}
        self._rlds_index = {}
        self._lru = OrderedDict()
        for suite in sorted(os.listdir(root)):
            suite_dir = os.path.join(root, suite)
            idx = os.path.join(suite_dir, "index.json")
            if os.path.isfile(idx):
                with open(idx) as f:
                    self._index[suite] = json.load(f)
                rlds_idx = os.path.join(suite_dir, "rlds_index.json")
                if os.path.isfile(rlds_idx):
                    with open(rlds_idx) as f:
                        self._rlds_index[suite] = json.load(f)
        if not self._index:
            raise FileNotFoundError(f"no suite index.json found under {root}")

    def suites(self):
        return list(self._index.keys())

    def episode_keys(self, suite: str):
        return list(self._index[suite].keys())

    def episode_path(self, suite: str, key: str):
        return os.path.join(self.root, suite, self._index[suite][key]["file"])

    def num_frames(self, suite: str, key: str) -> int:
        return int(self._index[suite][key]["num_frames"])

    def key_from_rlds(self, suite: str, episode_index: int, split: str = "train") -> str:
        if suite not in self._rlds_index or split not in self._rlds_index[suite]:
            raise KeyError(
                f"missing {suite}/rlds_index.json[{split!r}]; run geoforesight/build_rlds_index.py first"
            )
        keys = self._rlds_index[suite][split]
        if not 0 <= episode_index < len(keys):
            raise IndexError(f"RLDS episode {episode_index} outside {suite}/{split} mapping (N={len(keys)})")
        return keys[episode_index]

    def _get_episode(self, suite: str, key: str):
        ck = (suite, key)
        if ck in self._lru:
            self._lru.move_to_end(ck)
            return self._lru[ck]
        episode = _MmapEpisode(self.episode_path(suite, key))
        self._lru[ck] = episode
        if len(self._lru) > self.max_open_episodes:
            self._lru.popitem(last=False)
        return episode

    def get(self, suite: str, key: str, t: int, horizon: int,
            change_weighting: bool = True, w_floor: float = 0.1):
        episode = self._get_episode(suite, key)
        T = episode.F.shape[0]
        assert 0 <= t < T, f"t={t} out of range for {suite}/{key} (T={T})"
        V, G, D = episode.F.shape[1], episode.F.shape[2], episode.F.shape[-1]
        F_t = episode.feature(t)
        P_t = episode.points(t) if change_weighting else None
        F_future = np.zeros((horizon, V, G, G, D), dtype=np.float32)
        valid = np.zeros(horizon, dtype=np.float32)
        w = np.ones((horizon, V, G, G), dtype=np.float32)

        for k in range(1, horizon + 1):
            j = t + k
            if j >= T:
                continue
            valid[k - 1] = 1.0
            F_future[k - 1] = episode.feature(j)
            if change_weighting:
                disp = np.linalg.norm(episode.points(j) - P_t, axis=-1)
                dmax = disp.max()
                if dmax > 1e-8:
                    w[k - 1] = w_floor + (1.0 - w_floor) * (disp / dmax)

        return {"F_t": F_t, "F_future": F_future, "valid": valid, "w": w}

"""Offline VGGT cache extraction for GeoForesight.

Reads LIBERO HDF5 episodes (by default the *regenerated* `*_no_noops` files, whose frame
indices match RLDS training steps 1:1), runs a frozen VGGT on every frame (both camera
views), pools features/pointmaps to a GxG grid, and stores one mmap-friendly directory
per episode.

Example:
    python geoforesight/extract_vggt_cache.py \
        --libero_root /data/LIBERO/libero/datasets \
        --suites libero_spatial libero_object libero_goal libero_10 \
        --vggt_ckpt official_ckpts/vggt_model.pt \
        --out_dir /data/vggt_cache \
        --grid 8 --dtype int8 --batch_size 4

Multi-GPU: launch one process per GPU with --shard i --num_shards N (episodes are
round-robin sharded). Re-running skips episodes that already exist (resume-safe).
"""

import argparse
import fcntl
import json
import os
import sys

import h5py
import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # openvla-SF root
from geoforesight.cache_dataset import VIEWS, save_episode  # noqa: E402
from vggt.models.vggt import VGGT  # noqa: E402

OBS_KEYS = ("agentview_rgb", "eye_in_hand_rgb")  # must match VIEWS order
IMG_SIZE = 518  # VGGT input resolution


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--libero_root", required=True, help="dir containing suite dirs (e.g. .../libero/datasets)")
    p.add_argument("--suites", nargs="+", required=True, help="e.g. libero_spatial libero_10")
    p.add_argument("--data_suffix", default="_no_noops",
                   help="suffix of regenerated dirs; use '' to read raw HDF5 instead")
    p.add_argument("--vggt_ckpt", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--grid", type=int, default=8, help="spatial grid G (8 or 16)")
    p.add_argument("--dtype", choices=["int8", "fp16"], default="int8")
    p.add_argument("--batch_size", type=int, default=4, help="timesteps per VGGT forward")
    p.add_argument("--vggt_layer", type=int, default=-1, help="aggregator layer to cache (-1 = last)")
    p.add_argument("--rotate_180", type=int, default=1,
                   help="rotate images 180 deg to match RLDS training images (default 1)")
    p.add_argument("--skip_point", action="store_true", help="features only (no pointmaps / no w_p)")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--max_episodes", type=int, default=0, help="debug: stop after N episodes per suite")
    return p.parse_args()


def load_vggt(ckpt_path: str, device: str, skip_point: bool) -> VGGT:
    model = VGGT(
        enable_camera=False,
        enable_point=not skip_point,
        enable_depth=False,
        enable_track=False,
        feature_only=True,
    )
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"), strict=False)
    return model.to(device).eval()


def preprocess_images(imgs: np.ndarray, rotate_180: bool) -> torch.Tensor:
    """imgs: [T, V, H, W, 3] uint8 -> float32 tensor [T, V, 3, 518, 518] in [0,1]."""
    if rotate_180:
        imgs = imgs[:, :, ::-1, ::-1, :]
    x = torch.from_numpy(np.ascontiguousarray(imgs)).float() / 255.0
    x = x.permute(0, 1, 4, 2, 3)  # [T,V,3,H,W]
    t, v = x.shape[:2]
    x = Fn.interpolate(x.reshape(t * v, 3, *x.shape[-2:]), size=(IMG_SIZE, IMG_SIZE),
                       mode="bicubic", align_corners=False)
    return x.reshape(t, v, 3, IMG_SIZE, IMG_SIZE).clamp(0, 1)


@torch.no_grad()
def extract_episode(model, images: torch.Tensor, grid: int, batch_size: int,
                    vggt_layer: int, device: str, skip_point: bool):
    """images: [T,V,3,518,518]. Returns F [T,V,G,G,2048], P [T,V,G,G,3] (numpy float32)."""
    T, V = images.shape[:2]
    feats, points = [], []
    for s in range(0, T, batch_size):
        x = images[s:s + batch_size].to(device)  # [B,V,3,518,518]
        b = x.shape[0]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x)
        hidden = out["features"][vggt_layer]  # [B,V,N_total,2048]
        hidden = hidden[:, :, out["patch_start_idx"]:, :].float()
        n = hidden.shape[2]
        ph = int(round(n ** 0.5))
        assert ph * ph == n, f"non-square patch grid: {n}"
        f = hidden.reshape(b * V, ph, ph, hidden.shape[-1]).permute(0, 3, 1, 2)
        f = Fn.interpolate(f, size=(grid, grid), mode="bilinear", align_corners=True)
        f = f.permute(0, 2, 3, 1).reshape(b, V, grid, grid, hidden.shape[-1])
        feats.append(f.cpu().numpy())
        if not skip_point:
            p = out["world_points"].float()  # [B,V,H,W,3]
            p = p.reshape(b * V, *p.shape[2:]).permute(0, 3, 1, 2)
            p = Fn.adaptive_avg_pool2d(p, (grid, grid))
            p = p.permute(0, 2, 3, 1).reshape(b, V, grid, grid, 3)
            points.append(p.cpu().numpy())
    F = np.concatenate(feats, axis=0)
    P = np.concatenate(points, axis=0) if points else np.zeros((T, V, grid, grid, 3), np.float32)
    return F, P


def iter_episodes(suite_dir: str):
    """Yields (key, h5_path, demo_name) for every demo in every task file."""
    for fname in sorted(os.listdir(suite_dir)):
        if not fname.endswith(".hdf5"):
            continue
        task_name = fname[:-len("_demo.hdf5")] if fname.endswith("_demo.hdf5") else fname[:-5]
        path = os.path.join(suite_dir, fname)
        with h5py.File(path, "r") as f:
            demos = sorted(f["data"].keys(), key=lambda d: int(d.split("_")[1]))
        for demo in demos:
            yield f"{task_name}__{demo}", path, demo


def update_index(index_path, key, entry):
    """Merge one entry under an inter-process lock (multi-GPU extraction safe)."""
    lock_path = index_path + ".lock"
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with open(index_path) as f:
            index = json.load(f) if os.path.getsize(index_path) else {}
        index[key] = entry
        tmp = f"{index_path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump(index, f)
        os.replace(tmp, index_path)
        fcntl.flock(lock, fcntl.LOCK_UN)


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_vggt(args.vggt_ckpt, device, args.skip_point)
    print(f"[extract] VGGT loaded on {device}; grid={args.grid} dtype={args.dtype} "
          f"shard {args.shard}/{args.num_shards}")

    for suite in args.suites:
        suite_dir = os.path.join(args.libero_root, suite + args.data_suffix)
        assert os.path.isdir(suite_dir), f"suite dir not found: {suite_dir}"
        out_suite = os.path.join(args.out_dir, suite)
        os.makedirs(out_suite, exist_ok=True)
        index_path = os.path.join(out_suite, "index.json")
        # Serialize initial creation too: all extraction shards start together.
        with open(index_path + ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not os.path.isfile(index_path):
                with open(index_path, "w") as f:
                    json.dump({}, f)
            with open(index_path) as f:
                index = json.load(f)
            fcntl.flock(lock, fcntl.LOCK_UN)

        episodes = list(iter_episodes(suite_dir))[args.shard::args.num_shards]
        print(f"[extract] {suite}: {len(episodes)} episodes on this shard")
        done = 0
        for key, h5_path, demo in episodes:
            if key in index:
                continue
            out_path = os.path.join(out_suite, key)
            with h5py.File(h5_path, "r") as f:
                grp = f["data"][demo]
                num_frames = int(grp["actions"].shape[0])
                if not os.path.isdir(out_path):
                    imgs = np.stack([grp["obs"][k][()] for k in OBS_KEYS], axis=1)
                else:
                    imgs = None  # complete directory, but index update crashed previously
            entry = {"file": key, "num_frames": num_frames,
                     "source_file": os.path.basename(h5_path), "demo": demo}
            if imgs is None:
                update_index(index_path, key, entry)
                continue
            images = preprocess_images(imgs, bool(args.rotate_180))
            F, P = extract_episode(model, images, args.grid, args.batch_size,
                                   args.vggt_layer, device, args.skip_point)
            assert F.shape[0] == num_frames
            meta = {"suite": suite, "key": key, "num_frames": num_frames,
                    "grid": args.grid, "views": list(VIEWS),
                    "source_file": entry["source_file"], "demo": demo,
                    "vggt_layer": args.vggt_layer, "rotate_180": bool(args.rotate_180)}
            save_episode(out_path, F, P, meta, dtype=args.dtype)
            update_index(index_path, key, entry)
            done += 1
            if done % 10 == 0:
                print(f"[extract] {suite}: {done} episodes done (latest {key}, T={F.shape[0]})")
            if args.max_episodes and done >= args.max_episodes:
                break
        print(f"[extract] {suite}: finished, {done} episodes extracted this run")


if __name__ == "__main__":
    main()

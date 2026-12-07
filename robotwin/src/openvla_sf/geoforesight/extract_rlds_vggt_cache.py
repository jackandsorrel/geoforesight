import argparse
import json
import os

import tensorflow as tf

tf.config.set_visible_devices([], "GPU")

import dlimp as dl
import imageio
import numpy as np
import tensorflow_datasets as tfds
import torch

from geoforesight.cache_dataset import VIEWS, save_episode
from geoforesight.extract_vggt_cache import OBS_KEYS, extract_episode, load_vggt, preprocess_images, update_index


def decode_image(value):
    if isinstance(value, np.ndarray) and value.dtype == np.uint8 and value.ndim == 3:
        return value
    return imageio.imread(value)


def decode_image_sequence(values):
    if isinstance(values, np.ndarray) and values.dtype == np.uint8 and values.ndim == 4:
        return values
    return np.stack([decode_image(value) for value in values])


def finalize_index(out_suite: str):
    with open(os.path.join(out_suite, "index.json")) as f:
        index = json.load(f)
    prefix = next(iter(index)).rsplit("__traj_", 1)[0]
    expected = {f"{prefix}__traj_{i:04d}" for i in range(len(index))}
    if set(index) != expected:
        raise RuntimeError("Cache episodes are not a contiguous RLDS trajectory sequence")
    ordered = sorted(index, key=lambda key: int(key.rsplit("__traj_", 1)[1]))
    out = {"train": ordered}
    with open(os.path.join(out_suite, "rlds_index.json"), "w") as f:
        json.dump(out, f)
    print(f"Wrote {len(index)} RLDS mappings to {out_suite}/rlds_index.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root_dir", required=True)
    parser.add_argument("--dataset_name", default="robotwin_beat_block_hammer")
    parser.add_argument("--vggt_ckpt", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--grid", type=int, default=8)
    parser.add_argument("--dtype", choices=("int8", "fp16"), default="int8")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--vggt_layer", type=int, default=-1)
    parser.add_argument("--rotate_180", type=int, default=0)
    parser.add_argument("--skip_point", action="store_true")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--max_episodes", type=int, default=0)
    parser.add_argument("--finalize_only", action="store_true")
    args = parser.parse_args()

    out_suite = os.path.join(args.out_dir, args.dataset_name)
    os.makedirs(out_suite, exist_ok=True)
    if args.finalize_only:
        finalize_index(out_suite)
        return

    builder = tfds.builder(args.dataset_name, data_dir=args.data_root_dir)
    dataset = dl.DLataset.from_rlds(builder, split="train", shuffle=False, num_parallel_reads=1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError("VGGT cache extraction requires a CUDA GPU")
    model = load_vggt(args.vggt_ckpt, device, args.skip_point)
    index_path = os.path.join(out_suite, "index.json")
    if not os.path.exists(index_path):
        with open(index_path, "w") as f:
            json.dump({}, f)
    with open(index_path) as f:
        index = json.load(f)

    done = 0
    for episode_index, episode in enumerate(dataset.as_numpy_iterator()):
        if episode_index % args.num_shards != args.shard:
            continue
        key = f"{args.dataset_name}__traj_{episode_index:04d}"
        if key in index:
            continue
        images = np.stack(
            [decode_image_sequence(episode["observation"][name]) for name in OBS_KEYS], axis=1
        ).astype(np.uint8)
        num_frames = len(episode["joint_action"])
        if images.shape[0] != num_frames:
            raise ValueError(f"Image/action frame mismatch in {key}: {images.shape} vs {num_frames}")
        images = preprocess_images(images, bool(args.rotate_180))
        F, P = extract_episode(
            model, images, args.grid, args.batch_size, args.vggt_layer, device, args.skip_point
        )
        if F.shape[:2] != (num_frames, len(VIEWS)):
            raise ValueError(f"Unexpected feature shape in {key}: {F.shape}")
        meta = {
            "suite": args.dataset_name,
            "key": key,
            "num_frames": num_frames,
            "grid": args.grid,
            "views": list(VIEWS),
            "source_file": f"{args.dataset_name}.tfds",
            "demo": f"traj_{episode_index}",
            "vggt_layer": args.vggt_layer,
            "rotate_180": bool(args.rotate_180),
        }
        save_episode(os.path.join(out_suite, key), F, P, meta, dtype=args.dtype)
        update_index(index_path, key, {"file": key, "num_frames": num_frames})
        index[key] = {"file": key, "num_frames": num_frames}
        done += 1
        print(f"[extract] {key}: frames={num_frames} F={F.shape} P={P.shape}", flush=True)
        if args.max_episodes and done >= args.max_episodes:
            break
    print(f"[extract] finished {done} episodes for {args.dataset_name} shard {args.shard}/{args.num_shards}")


if __name__ == "__main__":
    main()

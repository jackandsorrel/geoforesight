"""Build an exact RLDS trajectory-index -> VGGT-cache episode mapping.

The official LIBERO RLDS records retain ``episode_metadata/file_path`` but not the
HDF5 demo number. Match the source filename and complete action sequence exactly,
then cross-check the ee/gripper state with a tight numerical tolerance. Replaying
MuJoCo can produce small platform-dependent state differences even when every
action is identical. This avoids assumptions about filename order, missing failed
demos, lexicographic demo IDs, or TFDS shard order.

Run after cache extraction, once per suite::

    python geoforesight/build_rlds_index.py \
      --data_root_dir /data/rlds --dataset_name libero_spatial_no_noops \
      --libero_root /data/LIBERO/libero/datasets --suite libero_spatial \
      --cache_dir /data/vggt_cache
"""

import argparse
import hashlib
import json
import os
import sys

import dlimp as dl
import h5py
import numpy as np
import tensorflow_datasets as tfds

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geoforesight.extract_vggt_cache import iter_episodes  # noqa: E402


def _array_hash(array):
    a = np.ascontiguousarray(np.asarray(array, dtype=np.float32))
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def _hdf5_signature(grp):
    actions = grp["actions"][()]
    states = np.concatenate([grp["obs"]["ee_states"][()], grp["obs"]["gripper_states"][()]], axis=-1)
    return _array_hash(actions), states


def _rlds_signature(steps):
    return _array_hash(steps["action"]), steps["observation"]["state"]


def _text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root_dir", required=True, help="TFDS root containing dataset_name")
    p.add_argument("--dataset_name", required=True, help="e.g. libero_spatial_no_noops")
    p.add_argument("--libero_root", required=True, help="LIBERO datasets root")
    p.add_argument("--suite", required=True, help="e.g. libero_spatial")
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--data_suffix", default="_no_noops")
    p.add_argument("--split", default="train")
    p.add_argument("--state_atol", type=float, default=0.1,
                   help="maximum absolute ee/gripper-state replay error tolerated after exact action matching")
    args = p.parse_args()

    suite_dir = os.path.join(args.cache_dir, args.suite)
    with open(os.path.join(suite_dir, "index.json")) as f:
        cache_index = json.load(f)
    hdf5_dir = os.path.join(args.libero_root, args.suite + args.data_suffix)

    candidates = {}
    for key, h5_path, demo in iter_episodes(hdf5_dir):
        if key not in cache_index:
            raise KeyError(f"HDF5 episode {key} is missing from the VGGT cache")
        with h5py.File(h5_path, "r") as f:
            action_digest, states = _hdf5_signature(f["data"][demo])
        ck = (os.path.basename(h5_path), action_digest)
        if ck in candidates:
            raise RuntimeError(f"identical action sequences in {h5_path}; manual disambiguation required")
        candidates[ck] = (key, states)

    builder = tfds.builder(args.dataset_name, data_dir=args.data_root_dir)
    # Use the exact dlimp entry point as training so _traj_index and read options match.
    dataset = dl.DLataset.from_rlds(builder, split=args.split, shuffle=False, num_parallel_reads=1)
    mapping, used = [], set()
    for episode_index, episode in enumerate(dataset.as_numpy_iterator()):
        traj_metadata = episode.get("traj_metadata", {})
        episode_metadata = traj_metadata.get("episode_metadata", traj_metadata)
        if "file_path" not in episode_metadata:
            raise KeyError("RLDS episode_metadata/file_path is required; use the official modified LIBERO RLDS data")
        actual_index = int(episode["_traj_index"][0])
        if actual_index != episode_index:
            raise RuntimeError(f"non-contiguous dlimp trajectory index: {actual_index} != {episode_index}")
        source = os.path.basename(_text(episode_metadata["file_path"][0]))
        action_digest, states = _rlds_signature(episode)
        ck = (source, action_digest)
        if ck not in candidates:
            raise KeyError(f"no HDF5/cache exact-action match for RLDS episode {episode_index}, source={source}")
        key, cached_states = candidates[ck]
        if states.shape != cached_states.shape or not np.allclose(states, cached_states, rtol=0, atol=args.state_atol):
            max_delta = float(np.abs(states - cached_states).max()) if states.shape == cached_states.shape else None
            raise RuntimeError(
                f"state mismatch for RLDS episode {episode_index}, cache={key}, max_delta={max_delta}"
            )
        if key in used:
            raise RuntimeError(f"cache episode {key} matched more than one RLDS trajectory")
        used.add(key)
        mapping.append(key)
        if (episode_index + 1) % 100 == 0:
            print(f"[rlds-index] matched {episode_index + 1} episodes")

    unused = set(cache_index) - used
    if unused:
        print(f"[rlds-index] {len(unused)} cached episodes are not referenced by this RLDS split")
    out = {args.split: mapping}
    out_path = os.path.join(suite_dir, "rlds_index.json")
    with open(out_path, "w") as f:
        json.dump(out, f)
    print(f"[rlds-index] wrote {len(mapping)} exact matches to {out_path}")


if __name__ == "__main__":
    main()

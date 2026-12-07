"""Sanity checks on an extracted VGGT cache.

    python geoforesight/verify_cache.py --cache_dir /data/vggt_cache [--full] [--demo_reader]

Checks files, shapes/dtypes, finite values, and frame counts. --full loads every
episode; default loads five per suite. --demo_reader exercises the mmap reader and
horizon/valid/change-weight logic. Exit code 0 means all checks passed.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geoforesight.cache_dataset import VggtCache, load_episode  # noqa: E402


def _tree_size(path):
    return sum(os.path.getsize(os.path.join(root, name)) for root, _, files in os.walk(path) for name in files)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--full", action="store_true")
    p.add_argument("--demo_reader", action="store_true")
    args = p.parse_args()

    cache = VggtCache(args.cache_dir)
    errors = []
    for suite in cache.suites():
        keys = cache.episode_keys(suite)
        total_frames = sum(cache.num_frames(suite, k) for k in keys)
        size_gb = sum(_tree_size(cache.episode_path(suite, k)) for k in keys) / 1e9
        has_rlds_index = suite in cache._rlds_index
        print(f"[{suite}] {len(keys)} episodes, {total_frames} frames, {size_gb:.1f} GB, "
              f"rlds_index={has_rlds_index}")

        for key in (keys if args.full else keys[:5]):
            try:
                F, P, meta = load_episode(cache.episode_path(suite, key))
            except Exception as e:  # noqa: BLE001
                errors.append(f"{suite}/{key}: load failed: {e}")
                continue
            T = cache.num_frames(suite, key)
            if F.shape[0] != T:
                errors.append(f"{suite}/{key}: frames mismatch F={F.shape[0]} index={T}")
            if F.shape[1] != len(meta["views"]) or F.shape[2] != F.shape[3] or F.shape[-1] != 2048:
                errors.append(f"{suite}/{key}: bad F shape {F.shape}")
            if not np.isfinite(F).all():
                errors.append(f"{suite}/{key}: NaN/Inf in F")
            if not np.isfinite(P).all():
                errors.append(f"{suite}/{key}: NaN/Inf in P")
            if meta["grid"] != F.shape[2]:
                errors.append(f"{suite}/{key}: meta grid {meta['grid']} != F grid {F.shape[2]}")

        if args.demo_reader and keys:
            key = keys[0]
            t = min(5, cache.num_frames(suite, key) - 1)
            out = cache.get(suite, key, t=t, horizon=8)
            assert out["F_future"].shape[0] == 8 and out["valid"].shape == (8,)
            assert out["w"].shape == (8, out["F_t"].shape[0], out["F_t"].shape[1], out["F_t"].shape[2])
            print(f"  reader demo: {key} t={t} valid={out['valid'].tolist()} "
                  f"w range [{out['w'].min():.3f}, {out['w'].max():.3f}]")

    if errors:
        print("\nFAILED:")
        for e in errors:
            print("  " + e)
        sys.exit(1)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()

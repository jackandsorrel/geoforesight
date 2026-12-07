import argparse
import math
import re
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--expected_steps", type=int, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--start_time", type=Path, required=True)
    parser.add_argument("--use_current_sf", action="store_true")
    args = parser.parse_args()

    required = [
        args.run_dir / "config.json",
        args.run_dir / "dataset_statistics.json",
        args.run_dir / "lora_adapter" / "adapter_config.json",
        args.run_dir / "lora_adapter" / "adapter_model.safetensors",
        args.run_dir / "action_head--latest_checkpoint.pt",
        args.run_dir / "proprio_projector--latest_checkpoint.pt",
        args.run_dir / "future_tokens--latest_checkpoint.pt",
        args.run_dir / "geo_head--latest_checkpoint.pt",
    ]
    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            raise AssertionError(f"Missing or empty checkpoint file: {path}")
    merged_weights = list(args.run_dir.glob("*.safetensors"))
    if not merged_weights or sum(path.stat().st_size for path in merged_weights) < 1_000_000_000:
        raise AssertionError("Merged OpenVLA weights were not saved")
    align_checkpoints = list(args.run_dir.glob("align_projector--*.pt"))
    if args.use_current_sf and not align_checkpoints:
        raise AssertionError("align_projector is missing although use_current_sf=True")
    if not args.use_current_sf and align_checkpoints:
        raise AssertionError("align_projector was saved although use_current_sf=False")

    log = args.log.read_text()
    gradient_norms = [float(value) for value in re.findall(r"\[train step\].*?gradient_norm=([0-9.eE+-]+)", log)]
    if len(gradient_norms) != args.expected_steps + 1:
        raise AssertionError(f"Expected {args.expected_steps + 1} optimizer steps, found {len(gradient_norms)}")
    if not all(math.isfinite(value) and value > 0 for value in gradient_norms):
        raise AssertionError("Non-finite or zero gradient norm found")
    if not re.search(rf"\[validation\] step={args.expected_steps} batches=[1-9][0-9]*", log):
        raise AssertionError("Final validation did not run")
    totals = [float(value) for value in re.findall(r"\[train forward\].*?total=([0-9.eE+-]+)", log)]
    if not totals or not all(math.isfinite(value) for value in totals):
        raise AssertionError("Non-finite or missing total loss found")

    elapsed = time.time() - int(args.start_time.read_text().strip())
    print(f"optimizer_steps: {len(gradient_norms)}")
    print(f"gradient_norm_range: [{min(gradient_norms):.6f}, {max(gradient_norms):.6f}]")
    print(f"train_total_loss_first_last: {totals[0]:.6f} -> {totals[-1]:.6f}")
    print(f"wall_time_seconds: {elapsed:.1f}; average_including_startup_and_save: {elapsed / len(gradient_norms):.3f}s/step")
    print("Development checkpoint, merged weights, gradients, losses, and validation: all checks passed")


if __name__ == "__main__":
    main()

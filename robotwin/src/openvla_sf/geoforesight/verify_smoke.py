import argparse
import math
import re
from pathlib import Path

import torch
from safetensors.torch import load_file


def load_component(checkpoint_dir: Path, component: str, step: int):
    if component == "lora_adapter":
        path = checkpoint_dir / "lora_adapter" / "adapter_model.safetensors"
        if not path.is_file():
            raise FileNotFoundError(path)
        return load_file(path)
    path = checkpoint_dir / f"{component}--{step}_checkpoint.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return torch.load(path, map_location="cpu", weights_only=True)


def verify_component(previous_dir: Path, final_dir: Path, component: str, previous_step: int, final_step: int):
    previous = load_component(previous_dir, component, previous_step)
    final = load_component(final_dir, component, final_step)
    if previous.keys() != final.keys():
        raise AssertionError(f"{component}: checkpoint keys differ between steps")
    max_delta = 0.0
    changed = False
    for key in final:
        before = previous[key]
        after = final[key]
        if before.shape != after.shape:
            raise AssertionError(f"{component}/{key}: shape changed")
        if not torch.isfinite(after).all():
            raise AssertionError(f"{component}/{key}: non-finite saved weights")
        delta = (after.float() - before.float()).abs().max().item()
        max_delta = max(max_delta, delta)
        changed = changed or not torch.equal(before, after)
    if not changed:
        raise AssertionError(f"{component}: weights did not change between steps {previous_step} and {final_step}")
    print(f"{component}: weights updated, max_abs_delta={max_delta:.8f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_root", type=Path, required=True)
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--final_step", type=int, default=2)
    parser.add_argument("--future_mode", choices=("single", "step"), required=True)
    parser.add_argument("--use_current_sf", action="store_true")
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()

    previous_step = args.final_step - 1
    previous_dir = args.run_root / f"{args.run_id}--{previous_step}_chkpt"
    final_dir = args.run_root / f"{args.run_id}--{args.final_step}_chkpt"
    for path in (final_dir / "dataset_statistics.json", final_dir / "lora_adapter" / "adapter_config.json"):
        if not path.is_file():
            raise FileNotFoundError(path)
    align_checkpoints = list(final_dir.glob("align_projector--*.pt"))
    if args.use_current_sf and not align_checkpoints:
        raise AssertionError("align_projector is missing although use_current_sf=True")
    if not args.use_current_sf and align_checkpoints:
        raise AssertionError("align_projector was saved although use_current_sf=False")

    components = ["lora_adapter", "action_head", "proprio_projector", "future_tokens", "geo_head"]
    if args.use_current_sf:
        components.append("align_projector")
    for component in components:
        verify_component(previous_dir, final_dir, component, previous_step, args.final_step)

    log = args.log.read_text()
    gradient_norms = [float(value) for value in re.findall(r"\[train step\].*?gradient_norm=([0-9.eE+-]+)", log)]
    if len(gradient_norms) < args.final_step + 1:
        raise AssertionError(f"Expected at least {args.final_step + 1} optimizer steps, found {len(gradient_norms)}")
    if not all(math.isfinite(value) and value > 0 for value in gradient_norms):
        raise AssertionError(f"Invalid gradient norms: {gradient_norms}")
    if not re.search(rf"\[validation\] step={args.final_step} batches=[1-9][0-9]*", log):
        raise AssertionError("Validation did not run at the final step")
    forward_lines = [line for line in log.splitlines() if "[train forward]" in line]
    if not forward_lines or not all("action=" in line and "align=" in line and "future=" in line and "total=" in line for line in forward_lines):
        raise AssertionError("Training forward passes did not print all loss components")
    if args.use_current_sf and any("align=off" in line for line in forward_lines):
        raise AssertionError("Current-frame SF loss was not computed")
    if args.future_mode == "step":
        expected = [f"future_k{k}=" for k in range(1, 9)]
        if not all(all(name in line for name in expected) for line in forward_lines):
            raise AssertionError("Step mode did not print all eight future-horizon losses")

    print(f"gradient_norms: {gradient_norms}")
    print("checkpoint, parameter updates, loss printing, and validation: all checks passed")


if __name__ == "__main__":
    main()

import os
from pathlib import Path

ROOT = Path("/root/rivermind-data")
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from huggingface_hub import snapshot_download  # noqa: E402

PROJECT = ROOT / "geoforesight" / "robotwin"
REPO = "siyuhsu/pi0_base_aloha_robotwin_full"
TASK_PREFIX = "pi0_beat_block_hammer_aug"


def main():
    checkpoint_root = PROJECT / "checkpoints"
    snapshot_dir = snapshot_download(
        repo_id=REPO,
        local_dir=checkpoint_root / TASK_PREFIX,
        allow_patterns=[
            f"{TASK_PREFIX}/30000/params/**",
            f"{TASK_PREFIX}/30000/assets/**",
            f"{TASK_PREFIX}/30000/_CHECKPOINT_METADATA",
            f"{TASK_PREFIX}/wandb_id.txt",
        ],
        max_workers=8,
    )
    checkpoint = Path(snapshot_dir) / "30000"
    for relative in ("params/_METADATA", "params/manifest.ocdbt", "params/ocdbt.process_0/manifest.ocdbt"):
        path = checkpoint / relative
        if not path.is_file():
            raise FileNotFoundError(path)
    assets = list((checkpoint / "assets").iterdir())
    if len(assets) != 1 or not (assets[0] / "norm_stats.json").is_file():
        raise FileNotFoundError("Expected exactly one RoboTwin norm_stats.json")

    expected = (
        PROJECT / "third_party" / "RoboTwin" / "policy" / "pi0" / "checkpoints"
        / "pi0_base_aloha_robotwin_full" / "demo_clean" / "30000"
    )
    expected.parent.mkdir(parents=True, exist_ok=True)
    if not expected.exists():
        expected.symlink_to(checkpoint)
    if expected.resolve() != checkpoint.resolve():
        raise RuntimeError(f"Unexpected checkpoint link: {expected} -> {expected.resolve()}")

    size = sum(path.stat().st_size for path in checkpoint.rglob("*") if path.is_file())
    print(f"Checkpoint ready: {expected}")
    print(f"Asset id: {assets[0].name}")
    print(f"Downloaded size: {size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()

import os
from pathlib import Path

ROOT = Path("/root/rivermind-data/geoforesight/robotwin")
os.environ.setdefault("HF_HOME", "/root/rivermind-data/hf_cache")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from huggingface_hub import snapshot_download  # noqa: E402


def main():
    path = snapshot_download(
        "jellyho/robotwin2_rlds",
        repo_type="dataset",
        local_dir=ROOT / "data" / "rlds",
        allow_patterns=[
            "robotwin_beat_block_hammer/*",
            "robotwin_click_alarmclock/*",
            "robotwin_lift_pot/*",
            "robotwin_place_fan/*",
            "robotwin_place_phone_stand/*",
            "robotwin_stack_bowls_two/*",
        ],
        max_workers=4,
    )
    print(path)


if __name__ == "__main__":
    main()

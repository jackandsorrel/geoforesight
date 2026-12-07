import os
from pathlib import Path

ROOT = Path("/root/rivermind-data")
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from huggingface_hub import snapshot_download  # noqa: E402


def download(repo_id, local_dir, *, repo_type=None, allow_patterns=None):
    print(f"Downloading {repo_id} to {local_dir}", flush=True)
    path = snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        local_dir=local_dir,
        allow_patterns=allow_patterns,
        max_workers=8,
    )
    print(f"Finished {repo_id}: {path}", flush=True)


def main():
    download("openvla/openvla-7b", ROOT / "models" / "openvla-7b")
    download("facebook/VGGT-1B", ROOT / "models" / "vggt", allow_patterns=["model.pt"])
    vggt_link = ROOT / "models" / "vggt_model.pt"
    if not vggt_link.exists():
        vggt_link.symlink_to(Path("vggt") / "model.pt")
    download(
        "openvla/modified_libero_rlds",
        ROOT / "data" / "rlds",
        repo_type="dataset",
        allow_patterns=["libero_spatial_no_noops/*"],
    )
    download(
        "yifengzhu-hf/LIBERO-datasets",
        ROOT / "data" / "libero",
        repo_type="dataset",
        allow_patterns=["libero_spatial/*"],
    )
    print("All LIBERO-Spatial smoke assets are present.", flush=True)


if __name__ == "__main__":
    main()

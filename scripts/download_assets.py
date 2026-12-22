#!/usr/bin/env python3
"""Minimal SHA-256 verified asset fetcher for the 5 ABC-130K rigid-body tasks.

Downloads only the small Apache-2.0 / MIT mesh archives required by each task
from the official public `amazon-far/abc` mirror (`https://abc-data.timehorizons.org/sim_assets/`).
Total download for all 5 tasks beyond the bundled `i2rt_yam` robot meshes is ~4.5 MB.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
BASE_URI = "https://abc-data.timehorizons.org/sim_assets/"
HTTP_HEADERS = {"User-Agent": "abc-prepare/1.0"}

# Exact package specs verified from amazon-far/abc `abc_sim/models/assets_manifest.json`
ASSET_PACKAGES: dict[str, dict[str, str | int]] = {
    "i2rt_yam": {
        "archive": "i2rt_yam.tar.gz",
        "sha256": "ed5144c0b4ae55da75a3701b5bad9ca3599977cc8b73c59996e5e1633749aad7",
        "size_bytes": 4566683,
    },
    "task_bins": {
        "archive": "task_bins.tar.gz",
        "sha256": "5229ca71cbcf4bf243033d42a384266b0f0cdf40388e0d59484678ac60095e21",
        "size_bytes": 128004,
    },
    "mug": {
        "archive": "mug.tar.gz",
        "sha256": "06fe8d31f4849443bcdbe6decc7151d77744f4877afd3ae6cd57b98f0d7c165d",
        "size_bytes": 365110,
    },
    "tray": {
        "archive": "tray.tar.gz",
        "sha256": "b130c04a7b72356d2336a60ab9ab68804035bbf7d8655d41d7b5f253fa715bea",
        "size_bytes": 34840,
    },
    "garbage_can": {
        "archive": "garbage_can.tar.gz",
        "sha256": "fee5374110e3a805539fb876962765db169c91bcba9d6bf92207551cf318d5a2",
        "size_bytes": 148683,
    },
    "brush_flat": {
        "archive": "brush_flat.tar.gz",
        "sha256": "1f6b3fddefd555b688c06f5dfb1cd111dc4e406bb3bee18f3fa42c90fd52007c",
        "size_bytes": 1796736,
    },
    "dustpan": {
        "archive": "dustpan.tar.gz",
        "sha256": "9746caee3de796f7da66c6d200f5a391c746e75c9941460f299fbd400b820761",
        "size_bytes": 809105,
    },
    "paper_ball": {
        "archive": "paper_ball.tar.gz",
        "sha256": "f3b816f9bc654f03c2af4e8f277e25b8881769c4132769fd6eb591a944bfcc08",
        "size_bytes": 1211610,
    },
}

TASK_REQUIRED_PACKAGES: dict[str, tuple[str, ...]] = {
    "put_the_plastic_bottles_in_the_bin": ("i2rt_yam",),
    "sort_the_legos_into_containers_by_color": ("i2rt_yam", "task_bins"),
    "load_the_plates_into_the_dish_rack": ("i2rt_yam",),
    "turn_the_mug_right_side_up": ("i2rt_yam", "mug", "tray"),
    "sweep_away_the_paper_scraps_from_the_table": (
        "i2rt_yam",
        "garbage_can",
        "brush_flat",
        "dustpan",
        "paper_ball",
    ),
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_package_installed(pkg_name: str, assets_dir: Path = ASSETS_DIR) -> bool:
    pkg_dir = assets_dir / pkg_name
    return pkg_dir.is_dir() and any(pkg_dir.rglob("*"))


def download_package(pkg_name: str, assets_dir: Path = ASSETS_DIR, force: bool = False) -> Path:
    if pkg_name not in ASSET_PACKAGES:
        raise ValueError(f"Unknown asset package: {pkg_name!r}")
    target = assets_dir / pkg_name
    if not force and is_package_installed(pkg_name, assets_dir):
        return target

    spec = ASSET_PACKAGES[pkg_name]
    url = BASE_URI + str(spec["archive"])
    expected_sha = str(spec["sha256"])
    assets_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"abc_asset_{pkg_name}_") as tmp:
        archive_path = Path(tmp) / str(spec["archive"])
        print(f"[assets] Downloading {pkg_name} ({int(spec['size_bytes']) / 1e6:.2f} MB) from {url} ...")
        req = urllib.request.Request(url, headers=HTTP_HEADERS)
        with urllib.request.urlopen(req, timeout=60) as resp, archive_path.open("wb") as out:
            shutil.copyfileobj(resp, out)

        got_sha = _sha256(archive_path)
        if got_sha != expected_sha:
            raise RuntimeError(
                f"SHA-256 mismatch for {pkg_name}: expected {expected_sha}, got {got_sha}"
            )

        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(assets_dir, filter="data")

    if not is_package_installed(pkg_name, assets_dir):
        raise RuntimeError(f"Package {pkg_name!r} extracted but directory {target} is empty")
    print(f"[assets] Installed {pkg_name} -> {target}")
    return target


def ensure_task_assets(task_name: str, assets_dir: Path = ASSETS_DIR) -> None:
    """Ensure all required mesh archives for `task_name` exist locally."""
    if task_name not in TASK_REQUIRED_PACKAGES:
        raise ValueError(
            f"Unknown task {task_name!r}. Valid tasks: {list(TASK_REQUIRED_PACKAGES)}"
        )
    for pkg in TASK_REQUIRED_PACKAGES[task_name]:
        download_package(pkg, assets_dir=assets_dir, force=False)


def ensure_all_assets(assets_dir: Path = ASSETS_DIR, force: bool = False) -> None:
    seen: set[str] = set()
    for pkgs in TASK_REQUIRED_PACKAGES.values():
        for pkg in pkgs:
            if pkg not in seen:
                download_package(pkg, assets_dir=assets_dir, force=force)
                seen.add(pkg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download minimal assets for the 5 ABC-130K tasks.")
    parser.add_argument(
        "--task",
        choices=list(TASK_REQUIRED_PACKAGES.keys()),
        default=None,
        help="Download assets for a single task (default: all 5 tasks).",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if already present.")
    parser.add_argument("--verify-only", action="store_true", help="Check installed assets without downloading.")
    args = parser.parse_args()

    if args.verify_only:
        missing = [
            pkg for pkg in ASSET_PACKAGES if not is_package_installed(pkg, ASSETS_DIR)
        ]
        if missing:
            print(f"[assets] MISSING packages: {missing}")
            raise SystemExit(1)
        print(f"[assets] All {len(ASSET_PACKAGES)} packages verified in {ASSETS_DIR}")
        return

    if args.task is not None:
        for pkg in TASK_REQUIRED_PACKAGES[args.task]:
            download_package(pkg, force=args.force)
    else:
        ensure_all_assets(force=args.force)


if __name__ == "__main__":
    main()

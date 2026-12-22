#!/usr/bin/env python3
"""Reproducible downloader and extractor for the ABC-130K bottles-in-bin slice.

Downloads:
  1. `i2rt_yam.tar.gz` — bimanual i2rt YAM robot STL meshes and base MJCF assets
  2. `bottles_in_bin_preview.tar` — preview episodes for `put_the_plastic_bottles_in_the_bin`

from `https://abc-data.timehorizons.org` using `User-Agent: abc-prepare/1.0`,
and extracts the exact 8-episode benchmark slice (`episode_metadata.json` and
`states_actions.bin`) into `data/episodes/` plus robot assets into `assets/`.

Usage:
  python scripts/download_slice.py --verify-only
  python scripts/download_slice.py
  python scripts/download_slice.py --include-videos --force
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "https://abc-data.timehorizons.org"
USER_AGENT = "abc-prepare/1.0"

ASSETS_ARCHIVE_NAME = "i2rt_yam.tar.gz"
PREVIEW_ARCHIVE_NAME = "bottles_in_bin_preview.tar"

# Candidate relative paths under BASE_URL (tried in order unless overridden via CLI)
ASSETS_CANDIDATE_PATHS = (
    "assets/i2rt_yam.tar.gz",
    "i2rt_yam.tar.gz",
)
PREVIEW_CANDIDATE_PATHS = (
    "preview/bottles_in_bin_preview.tar",
    "bottles_in_bin_preview.tar",
)

# Exact 8-episode benchmark slice and expected step counts (float64 x 28 = 224 bytes/step)
SLICE_EPISODES: dict[str, int] = {
    "episode_019e1f82-29d3-7f81-9a24-3bad900219d8": 708,
    "episode_019e226b-cea3-76b7-8a5f-32e10945914c": 886,
    "episode_182286a1-c86f-4c2c-836e-615430f8ac25": 636,
    "episode_1cda42f1-ae04-49c9-a67d-22e475efe13d": 1706,
    "episode_63d58f2b-eb63-4410-831a-18acf1aa411c": 500,
    "episode_65b962d1-cebc-469a-8827-99b19d2fdb95": 371,
    "episode_843ced35-5c30-4987-ae54-8d7197df52c3": 1294,
    "episode_c23c6368-ca82-4a91-babc-6a0ed7650ff9": 345,
}

BYTES_PER_STEP = 28 * 8  # 14 state + 14 action float64 values


def _download_with_candidates(
    base_url: str,
    candidate_paths: tuple[str, ...],
    explicit_url: str | None,
    dest_path: Path,
) -> str:
    urls = [explicit_url] if explicit_url else [f"{base_url.rstrip('/')}/{p}" for p in candidate_paths]
    last_err: Exception | None = None
    for url in urls:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            print(f"[download] GET {url}")
            with urllib.request.urlopen(req, timeout=120) as resp, dest_path.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
            size_mb = dest_path.stat().st_size / (1024 * 1024)
            print(f"[download] Saved {dest_path.name} ({size_mb:.2f} MiB)")
            return url
        except urllib.error.HTTPError as exc:
            print(f"[download] HTTP {exc.code} for {url}", file=sys.stderr)
            last_err = exc
        except urllib.error.URLError as exc:
            print(f"[download] Network error for {url}: {exc}", file=sys.stderr)
            last_err = exc
    raise RuntimeError(f"Failed to download {dest_path.name} from {urls}: {last_err}")


def _safe_extract_member(tar: tarfile.TarFile, member: tarfile.TarInfo, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    src = tar.extractfile(member)
    if src is None:
        return
    with src, target_path.open("wb") as dst:
        shutil.copyfileobj(src, dst)


def extract_assets(archive_path: Path, assets_dir: Path) -> None:
    """Extract `i2rt_yam.tar.gz` so STL meshes land at `assets/i2rt_yam/assets/*.stl`."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            parts = [p for p in Path(member.name).parts if p not in ("", ".")]
            if not parts or ".." in parts:
                continue
            # Normalize whether tarball already has leading `i2rt_yam/` or not
            if parts[0] != "i2rt_yam":
                rel = Path("i2rt_yam", *parts)
            else:
                rel = Path(*parts)
            _safe_extract_member(tar, member, assets_dir / rel)
            extracted += 1
    print(f"[extract] Extracted {extracted} asset files into {assets_dir / 'i2rt_yam'}")


def extract_episode_slice(
    archive_path: Path,
    episodes_dir: Path,
    *,
    all_episodes: bool = False,
    include_videos: bool = False,
) -> None:
    """Extract episode metadata + `states_actions.bin` (and optional videos) from preview tar."""
    episodes_dir.mkdir(parents=True, exist_ok=True)
    wanted_episodes = None if all_episodes else set(SLICE_EPISODES.keys())
    wanted_files = {"episode_metadata.json", "states_actions.bin"}

    extracted = 0
    with tarfile.open(archive_path, "r:*") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            parts = [p for p in Path(member.name).parts if p not in ("", ".")]
            if not parts or ".." in parts:
                continue
            ep_idx = next((i for i, p in enumerate(parts) if p.startswith("episode_")), None)
            if ep_idx is None or ep_idx + 1 >= len(parts):
                continue
            ep_name = parts[ep_idx]
            if wanted_episodes is not None and ep_name not in wanted_episodes:
                continue
            rel_inside_ep = Path(*parts[ep_idx + 1 :])
            if not include_videos and rel_inside_ep.name not in wanted_files:
                continue
            _safe_extract_member(tar, member, episodes_dir / ep_name / rel_inside_ep)
            extracted += 1
    print(f"[extract] Extracted {extracted} episode files into {episodes_dir}")


def verify_local_slice(repo_root: Path) -> bool:
    """Verify local robot assets and all 8 slice episodes."""
    ok = True
    stl_dir = repo_root / "assets" / "i2rt_yam" / "assets"
    required_stls = [f"model2__{i}.stl" for i in range(2, 18)] + [
        "model2.stl",
        "base_visual_gate.stl",
        "d405.stl",
    ]
    missing_stls = [f for f in required_stls if not (stl_dir / f).is_file()]
    if missing_stls:
        print(f"[verify] MISSING STLs in {stl_dir}: {missing_stls}", file=sys.stderr)
        ok = False
    else:
        print(f"[verify] Assets OK: {len(required_stls)} STL meshes present in {stl_dir}")

    episodes_dir = repo_root / "data" / "episodes"
    for ep_name, expected_steps in SLICE_EPISODES.items():
        ep_dir = episodes_dir / ep_name
        meta_path = ep_dir / "episode_metadata.json"
        bin_path = ep_dir / "states_actions.bin"
        if not meta_path.is_file() or not bin_path.is_file():
            print(f"[verify] MISSING files for {ep_name}", file=sys.stderr)
            ok = False
            continue
        meta = json.loads(meta_path.read_text())
        num_steps = int(meta["num_steps"])
        actual_bytes = bin_path.stat().st_size
        expected_bytes = expected_steps * BYTES_PER_STEP
        if num_steps != expected_steps or actual_bytes != expected_bytes:
            print(
                f"[verify] MISMATCH {ep_name}: steps={num_steps} (expected {expected_steps}), "
                f"bytes={actual_bytes} (expected {expected_bytes})",
                file=sys.stderr,
            )
            ok = False
    if ok:
        total_steps = sum(SLICE_EPISODES.values())
        print(
            f"[verify] Episodes OK: {len(SLICE_EPISODES)}/8 episodes verified "
            f"({total_steps} total 30 Hz steps)"
        )
    return ok


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=default_root)
    parser.add_argument("--base-url", type=str, default=BASE_URL)
    parser.add_argument("--assets-url", type=str, default=None)
    parser.add_argument("--preview-url", type=str, default=None)
    parser.add_argument("--all-episodes", action="store_true", help="Extract all preview episodes.")
    parser.add_argument(
        "--include-videos", action="store_true", help="Also extract camera videos from preview tar."
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-download and overwrite existing local files."
    )
    parser.add_argument(
        "--verify-only", action="store_true", help="Only verify existing local assets & episodes."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root: Path = args.repo_root.resolve()
    assets_dir = repo_root / "assets"
    episodes_dir = repo_root / "data" / "episodes"

    if args.verify_only:
        return 0 if verify_local_slice(repo_root) else 1

    need_assets = args.force or not (assets_dir / "i2rt_yam" / "assets" / "model2.stl").is_file()
    need_episodes = args.force or not all(
        (episodes_dir / ep / "states_actions.bin").is_file() for ep in SLICE_EPISODES
    )

    if not need_assets and not need_episodes:
        print("[download_slice] Local assets and 8-episode slice already present (use --force to re-fetch).")
        return 0 if verify_local_slice(repo_root) else 1

    with tempfile.TemporaryDirectory(prefix="abc_slice_") as tmp:
        tmp_dir = Path(tmp)
        if need_assets:
            assets_tar = tmp_dir / ASSETS_ARCHIVE_NAME
            _download_with_candidates(
                args.base_url, ASSETS_CANDIDATE_PATHS, args.assets_url, assets_tar
            )
            extract_assets(assets_tar, assets_dir)

        if need_episodes:
            preview_tar = tmp_dir / PREVIEW_ARCHIVE_NAME
            _download_with_candidates(
                args.base_url, PREVIEW_CANDIDATE_PATHS, args.preview_url, preview_tar
            )
            extract_episode_slice(
                preview_tar,
                episodes_dir,
                all_episodes=args.all_episodes,
                include_videos=args.include_videos,
            )

    return 0 if verify_local_slice(repo_root) else 1


if __name__ == "__main__":
    raise SystemExit(main())

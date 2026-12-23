#!/usr/bin/env python3
"""Render ultra-minimal Before vs. After & Showcase MP4s for OmniReset Pure-PPO Policies.

Every rollout starts STRICTLY from the true tabletop initial state (`reset_mode="eval"`,
0% mid-task resets) using the actual saved PPO policy checkpoints (`untrained_model.zip`
vs. `best_model.zip`) trained purely with task-agnostic 0/1 sparse rewards.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO

from env.omnireset_env import ALL5_TASKS, OmniResetEnv

TASK_LABELS: dict[str, str] = {
    "bottles": "Bottles",
    "lego_sorting": "LEGO Sort",
    "dishrack": "Dishrack",
    "mug_flip": "Mug Flip",
    "sweep": "Sweep",
}

TASK_CAMERAS: dict[str, tuple[list[float], float, float, float]] = {
    "bottles": ([0.56, 0.08, 0.88], 1.18, -30.0, 12.0),
    "lego_sorting": ([0.62, 0.14, 0.83], 1.05, -34.0, 14.0),
    "dishrack": ([0.52, -0.02, 0.88], 1.15, -28.0, 22.0),
    "mug_flip": ([0.55, -0.06, 0.88], 1.12, -26.0, 18.0),
    "sweep": ([0.58, 0.04, 0.88], 1.15, -32.0, 12.0),
}

PANE_W, PANE_H = 512, 384
HDR_H = 38
FPS = 30


def _load_font(size: int, bold: bool = False):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for p in candidates:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


FONT_TITLE = _load_font(18, bold=True)
FONT_PILL = _load_font(13, bold=True)


def _make_cam(task: str) -> mujoco.MjvCamera:
    lookat, dist, elev, azim = TASK_CAMERAS[task]
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = float(dist)
    cam.elevation = float(elev)
    cam.azimuth = float(azim)
    return cam


def _encode_mp4(frames: list[np.ndarray], out_path: Path, width: int, height: int, fps: int = FPS) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{width}x{height}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-", "-an",
        "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-preset", "fast",
        "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {err[-400:]}")


def _rollout_frames(
    env: OmniResetEnv,
    model: PPO,
    renderer: mujoco.Renderer,
    cam: mujoco.MjvCamera,
    *,
    seed: int = 0,
    max_steps: int | None = None,
    hold_after_succ: int = 18,
    stride: int = 1,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    obs, _ = env.reset(seed=seed, options={"reset_mode": "eval"})
    limit = env.max_episode_steps if max_steps is None else min(max_steps, env.max_episode_steps)
    frames: list[np.ndarray] = []
    renderer.update_scene(env.data, camera=cam)
    frames.append(renderer.render().copy())

    succ = False
    exploit = False
    steps = 0
    for t in range(limit):
        act, _ = model.predict(obs, deterministic=True)
        obs, _r, term, trunc, info = env.step(act)
        steps = t + 1
        if steps % stride == 0 or term or trunc:
            renderer.update_scene(env.data, camera=cam)
            frames.append(renderer.render().copy())
        if info["clean_success"] and not info["exploit"]:
            succ = True
        if info["exploit"]:
            exploit = True
        if term or trunc:
            break

    # Gently continue physics with zero-delta hold so viewer sees object settle cleanly!
    if succ and hold_after_succ > 0:
        zero_act = np.zeros(14, dtype=np.float32)
        for _ in range(hold_after_succ):
            env.step(zero_act)
            renderer.update_scene(env.data, camera=cam)
            frames.append(renderer.render().copy())

    return frames, {"clean_success": succ, "exploit": exploit, "steps": steps}


def _compose_side_by_side(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    task_label: str,
    right_done: bool,
) -> np.ndarray:
    full_w = PANE_W * 2 + 4
    full_h = PANE_H + HDR_H
    canvas = Image.new("RGB", (full_w, full_h), (15, 23, 42))
    canvas.paste(Image.fromarray(left_rgb), (0, HDR_H))
    canvas.paste(Image.fromarray(right_rgb), (PANE_W + 4, HDR_H))
    draw = ImageDraw.Draw(canvas)

    # Left pill: BEFORE
    draw.rounded_rectangle([12, 8, 92, 30], radius=5, fill=(100, 116, 139))
    draw.text((22, 11), "BEFORE", font=FONT_PILL, fill=(255, 255, 255))

    # Center task label (2 words max)
    tb = draw.textbbox((0, 0), task_label, font=FONT_TITLE)
    tw = tb[2] - tb[0]
    draw.text(((full_w - tw) // 2, 9), task_label, font=FONT_TITLE, fill=(248, 250, 252))

    # Right pill: AFTER
    pill_color = (22, 163, 74) if right_done else (37, 99, 235)
    draw.rounded_rectangle([full_w - 86, 8, full_w - 12, 30], radius=5, fill=pill_color)
    draw.text((full_w - 74, 11), "AFTER", font=FONT_PILL, fill=(255, 255, 255))

    return np.asarray(canvas, dtype=np.uint8)


def _compose_single(rgb: np.ndarray, task_label: str, done: bool) -> np.ndarray:
    full_w = PANE_W
    full_h = PANE_H + HDR_H
    canvas = Image.new("RGB", (full_w, full_h), (15, 23, 42))
    canvas.paste(Image.fromarray(rgb), (0, HDR_H))
    draw = ImageDraw.Draw(canvas)
    draw.text((14, 9), task_label, font=FONT_TITLE, fill=(248, 250, 252))
    pill_color = (22, 163, 74) if done else (37, 99, 235)
    label = "DONE" if done else "RL"
    draw.rounded_rectangle([full_w - 70, 8, full_w - 12, 30], radius=5, fill=pill_color)
    draw.text((full_w - 58 if done else full_w - 50, 11), label, font=FONT_PILL, fill=(255, 255, 255))
    return np.asarray(canvas, dtype=np.uint8)


TASK_REAL_CLIPS: dict[str, tuple[str, float, float]] = {
    "bottles": ("bottles_real.mp4", 2.0, 7.0),
    "lego_sorting": ("lego_sorting_real.mp4", 7.5, 13.0),
    "sweep": ("sweep_real.mp4", 1.0, 7.5),
}


def _load_real_demo_frames(
    real_dir: Path | None, task: str, n_target_frames: int, width: int, height: int
) -> list[np.ndarray] | None:
    """Decode & center-crop the official ABC-130K real demo clip resampled to `n_target_frames`."""
    if real_dir is None or task not in TASK_REAL_CLIPS:
        return None
    fname, t_start, t_end = TASK_REAL_CLIPS[task]
    clip_path = real_dir / fname
    if not clip_path.is_file():
        return None
    dur = max(0.5, t_end - t_start)
    sample_fps = float(n_target_frames) / dur
    vf = f"fps={sample_fps:.4f},scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}"
    cmd = [
        "ffmpeg", "-v", "error",
        "-ss", f"{t_start:.2f}", "-t", f"{dur:.2f}",
        "-i", str(clip_path),
        "-vf", vf,
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd)
    frame_bytes = width * height * 3
    n_dec = len(raw) // frame_bytes
    if n_dec == 0:
        return None
    arr = np.frombuffer(raw[: n_dec * frame_bytes], dtype=np.uint8).reshape(n_dec, height, width, 3)
    return [arr[min(i, n_dec - 1)].copy() for i in range(n_target_frames)]


def _compose_three_col(
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    real_rgb: np.ndarray,
    task_label: str,
    after_done: bool,
) -> np.ndarray:
    gap = 4
    full_w = PANE_W * 3 + gap * 2
    full_h = PANE_H + HDR_H
    canvas = Image.new("RGB", (full_w, full_h), (15, 23, 42))
    canvas.paste(Image.fromarray(before_rgb), (0, HDR_H))
    canvas.paste(Image.fromarray(after_rgb), (PANE_W + gap, HDR_H))
    canvas.paste(Image.fromarray(real_rgb), (PANE_W * 2 + gap * 2, HDR_H))
    draw = ImageDraw.Draw(canvas)

    # Col 1 pill: BEFORE
    draw.rounded_rectangle([12, 8, 92, 30], radius=5, fill=(100, 116, 139))
    draw.text((22, 11), "BEFORE", font=FONT_PILL, fill=(255, 255, 255))

    # Col 2 header: Task label + AFTER pill
    col2_x = PANE_W + gap
    draw.text((col2_x + 12, 9), task_label, font=FONT_TITLE, fill=(248, 250, 252))
    pill_color = (22, 163, 74) if after_done else (37, 99, 235)
    draw.rounded_rectangle([col2_x + PANE_W - 84, 8, col2_x + PANE_W - 10, 30], radius=5, fill=pill_color)
    draw.text((col2_x + PANE_W - 72, 11), "AFTER", font=FONT_PILL, fill=(255, 255, 255))

    # Col 3 pill: REAL DEMO
    col3_x = PANE_W * 2 + gap * 2
    draw.rounded_rectangle([col3_x + PANE_W - 112, 8, col3_x + PANE_W - 10, 30], radius=5, fill=(217, 119, 6))
    draw.text((col3_x + PANE_W - 100, 11), "REAL DEMO", font=FONT_PILL, fill=(255, 255, 255))

    return np.asarray(canvas, dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render minimal OmniReset Before/After and Showcase MP4s.")
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "results" / "omnireset_checkpoints")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "videos")
    parser.add_argument("--real-demos-dir", type=Path, default=None, help="Directory with official ABC-130K real demo clips")
    parser.add_argument("--tasks", nargs="+", default=list(ALL5_TASKS), choices=list(ALL5_TASKS))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ba_reel: list[np.ndarray] = []
    showcase_reel: list[np.ndarray] = []
    per_task_ba_frames: list[list[np.ndarray]] = []
    per_task_3col_frames: list[list[np.ndarray]] = []
    qa_rows: list[Image.Image] = []
    report: dict[str, Any] = {}

    for idx, task in enumerate(args.tasks, 1):
        tdir = args.ckpt_dir / task
        best_path = tdir / "best_model.zip"
        untrained_path = tdir / "untrained_model.zip"
        if not best_path.is_file():
            print(f"[SKIP] {task}: missing {best_path}", flush=True)
            continue

        env = OmniResetEnv(task, reset_mode="eval")
        renderer = mujoco.Renderer(env.model, height=PANE_H, width=PANE_W)
        cam = _make_cam(task)

        load_kwargs = dict(
            device="cpu",
            custom_objects={
                "learning_rate": 0.0,
                "lr_schedule": lambda _: 0.0,
                "clip_range": lambda _: 0.2,
            },
        )
        best_model = PPO.load(str(best_path), **load_kwargs)
        if untrained_path.is_file():
            untrained_model = PPO.load(str(untrained_path), **load_kwargs)
        else:
            # Fresh untrained PPO with identical spaces if checkpoint wasn't saved
            untrained_model = PPO("MlpPolicy", env, device="cpu", seed=0)

        # Render AFTER first so we match clip length cleanly (2x stride for long bimanual tasks so reel stays snappy)
        stride = 2 if task in ("dishrack", "mug_flip") else 1
        after_frs, after_info = _rollout_frames(env, best_model, renderer, cam, seed=args.seed, stride=stride)
        before_frs, before_info = _rollout_frames(
            env, untrained_model, renderer, cam, seed=args.seed, max_steps=after_info["steps"] + 20, hold_after_succ=0, stride=stride
        )

        n_fr = len(after_frs)
        label = TASK_LABELS[task]
        task_ba: list[np.ndarray] = []
        task_show: list[np.ndarray] = []
        done_frame_start = max(0, n_fr - 18) if after_info["clean_success"] else n_fr + 1

        for k in range(n_fr):
            l_fr = before_frs[min(k, len(before_frs) - 1)]
            r_fr = after_frs[k]
            done_now = k >= done_frame_start
            task_ba.append(_compose_side_by_side(l_fr, r_fr, label, done_now))
            task_show.append(_compose_single(r_fr, label, done_now))

        per_task_path = args.out_dir / f"{idx:02d}_{task}_omnireset.mp4"
        _encode_mp4(task_ba, per_task_path, PANE_W * 2 + 4, PANE_H + HDR_H, fps=FPS)
        per_task_ba_frames.append(task_ba)
        ba_reel.extend(task_ba)
        showcase_reel.extend(task_show)

        # Optional 3-column: BEFORE | AFTER | REAL DEMO (stretched smoothly to ~4.5s / 135 frames so sim & real align visually!)
        if args.real_demos_dir is not None:
            target_3col_len = 135  # 4.5s @ 30fps
            real_frs = _load_real_demo_frames(args.real_demos_dir, task, target_3col_len, PANE_W, PANE_H)
            if real_frs is not None:
                task_3col: list[np.ndarray] = []
                for k in range(target_3col_len):
                    u = float(k) / float(max(1, target_3col_len - 1))
                    sim_i = min(n_fr - 1, int(round(u * (n_fr - 1))))
                    l_fr = before_frs[min(sim_i, len(before_frs) - 1)]
                    r_fr = after_frs[sim_i]
                    done_now = sim_i >= done_frame_start
                    task_3col.append(_compose_three_col(l_fr, r_fr, real_frs[k], label, done_now))
                per_task_3col_path = args.out_dir / f"{idx:02d}_{task}_before_after_real.mp4"
                _encode_mp4(task_3col, per_task_3col_path, PANE_W * 3 + 8, PANE_H + HDR_H, fps=FPS)
                per_task_3col_frames.append(task_3col)

        # 5-frame QA strip (0%, 25%, 50%, 75%, final) of the AFTER rollout
        strip = Image.new("RGB", (PANE_W * 5, PANE_H + HDR_H), (15, 23, 42))
        for j, frac in enumerate((0.0, 0.25, 0.50, 0.75, 0.99)):
            fi = min(len(task_show) - 1, int(frac * (len(task_show) - 1)))
            strip.paste(Image.fromarray(task_show[fi]), (j * PANE_W, 0))
        qa_rows.append(strip)

        report[task] = {"before": before_info, "after": after_info, "video": str(per_task_path)}
        print(
            f"[{task:12s}] BEFORE succ={before_info['clean_success']} | "
            f"AFTER succ={after_info['clean_success']} exploit={after_info['exploit']} steps={after_info['steps']}",
            flush=True,
        )
        renderer.close()
        env.close()

    if ba_reel:
        n_tasks = len(per_task_ba_frames)
        prefix = f"all{n_tasks}" if n_tasks != 5 else "all5"
        ba_path = args.out_dir / f"{prefix}_omnireset_before_after.mp4"
        _encode_mp4(ba_reel, ba_path, PANE_W * 2 + 4, PANE_H + HDR_H, fps=FPS)
        show_path = args.out_dir / f"{prefix}_omnireset_rl_showcase.mp4"
        _encode_mp4(showcase_reel, show_path, PANE_W, PANE_H + HDR_H, fps=FPS)
        print(f"Saved {ba_path} ({len(ba_reel)/FPS:.1f}s) and {show_path} ({len(showcase_reel)/FPS:.1f}s)", flush=True)

        # Simultaneous stacked Before vs. After grid (all rendered tasks playing side-by-side at once!)
        if n_tasks >= 2:
            row_w = PANE_W * 2 + 4
            row_h = PANE_H + HDR_H
            # Scale rows cleanly so stacked height fits 1080p comfortably (3 rows -> 960x1080ish)
            scale = 0.85 if n_tasks == 3 else (0.55 if n_tasks >= 4 else 1.0)
            sw = int(round(row_w * scale)) // 2 * 2
            sh = int(round(row_h * scale)) // 2 * 2
            max_len = max(len(frs) for frs in per_task_ba_frames)
            grid_frames: list[np.ndarray] = []
            # Play at 0.75x (15fps->22fps feel by repeating or native 24fps) & loop 2x so viewer catches every detail
            for _loop in range(2):
                for k in range(max_len):
                    canvas = Image.new("RGB", (sw, sh * n_tasks), (15, 23, 42))
                    for r_i, frs in enumerate(per_task_ba_frames):
                        fr = frs[min(k, len(frs) - 1)]
                        im = Image.fromarray(fr).resize((sw, sh), Image.Resampling.LANCZOS)
                        canvas.paste(im, (0, r_i * sh))
                    grid_frames.append(np.asarray(canvas, dtype=np.uint8))
            grid_path = args.out_dir / f"before_and_after_{n_tasks}_side_by_side.mp4"
            _encode_mp4(grid_frames, grid_path, sw, sh * n_tasks, fps=24)
            print(f"Saved simultaneous grid {grid_path} ({len(grid_frames)/24:.1f}s, {sw}x{sh*n_tasks})", flush=True)

        if len(per_task_3col_frames) >= 2:
            n3 = len(per_task_3col_frames)
            row_w3 = PANE_W * 3 + 8
            row_h3 = PANE_H + HDR_H
            scale3 = 0.84 if n3 == 3 else 0.65
            sw3 = int(round(row_w3 * scale3)) // 2 * 2
            sh3 = int(round(row_h3 * scale3)) // 2 * 2
            max_len3 = max(len(frs) for frs in per_task_3col_frames)
            grid3_frames: list[np.ndarray] = []
            for k in range(max_len3):
                canvas = Image.new("RGB", (sw3, sh3 * n3), (15, 23, 42))
                for r_i, frs in enumerate(per_task_3col_frames):
                    fr = frs[min(k, len(frs) - 1)]
                    im = Image.fromarray(fr).resize((sw3, sh3), Image.Resampling.LANCZOS)
                    canvas.paste(im, (0, r_i * sh3))
                grid3_frames.append(np.asarray(canvas, dtype=np.uint8))
            grid3_path = args.out_dir / f"before_after_real_{n3}_side_by_side.mp4"
            _encode_mp4(grid3_frames, grid3_path, sw3, sh3 * n3, fps=FPS)
            print(f"Saved 3-col BEFORE|AFTER|REAL grid {grid3_path} ({len(grid3_frames)/FPS:.1f}s, {sw3}x{sh3*n3})", flush=True)

    if qa_rows:
        qa = Image.new("RGB", (PANE_W * 5, (PANE_H + HDR_H) * len(qa_rows)), (15, 23, 42))
        for r_i, row in enumerate(qa_rows):
            qa.paste(row, (0, r_i * (PANE_H + HDR_H)))
        qa_path = args.out_dir / "all5_omnireset_qa_sheet.png"
        qa.save(qa_path)
        print(f"Saved QA contact sheet: {qa_path}", flush=True)

    (args.out_dir / "omnireset_render_summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

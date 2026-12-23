#!/usr/bin/env python3
"""Render ultra-minimal Before vs. After & 3-Column (BEFORE | AFTER | REAL DEMO) MP4s
for Paper-Faithful OmniReset 10 Hz Cartesian Policies (arXiv:2603.15789v3).

Every rollout starts STRICTLY from the true tabletop initial state (`reset_mode="eval"`,
0% mid-task resets) and renders smooth 30 fps physics frames during each 10 Hz policy step.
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
import torch
from PIL import Image, ImageDraw, ImageFont

from env.omnireset_env import ALL5_TASKS, OmniResetEnv
from scripts.train_omnireset_gpu import load_policy_checkpoint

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

# Official ABC-130K clips (real hardware for bottles/lego/sweep, official abc.bot ref for dishrack)
TASK_REAL_CLIPS: dict[str, tuple[str, float, float, str]] = {
    "bottles": ("bottles_real.mp4", 2.0, 7.0, "REAL DEMO"),
    "lego_sorting": ("lego_sorting_real.mp4", 7.5, 13.0, "REAL DEMO"),
    "sweep": ("sweep_real.mp4", 1.0, 7.5, "REAL DEMO"),
    "dishrack": ("dishrack_abc.mp4", 0.0, 10.0, "ABC REF"),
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


@torch.no_grad()
def _rollout_frames(
    env: OmniResetEnv,
    policy: Any,
    renderer: mujoco.Renderer,
    cam: mujoco.MjvCamera,
    *,
    seed: int = 0,
    max_steps: int | None = None,
    hold_after_succ: int = 12,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Run 10 Hz policy rollout, duplicating cleanly to 30 fps (3 frames per 10 Hz step)."""
    obs, _ = env.reset(seed=seed, options={"reset_mode": "eval"})
    limit = env.max_episode_steps if max_steps is None else min(max_steps, env.max_episode_steps)
    frames: list[np.ndarray] = []
    renderer.update_scene(env.data, camera=cam)
    frames.append(renderer.render().copy())

    ever_succ = False
    exploit = False
    first_succ_step = limit
    steps_after_succ = 0
    steps = 0

    for t in range(limit):
        act = policy.act_deterministic(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
        obs, _r, term, trunc, info = env.step(act)
        steps = t + 1
        renderer.update_scene(env.data, camera=cam)
        fr = renderer.render().copy()
        # 10 Hz -> 30 fps (3 frames per 0.1s step)
        frames.extend([fr, fr.copy(), fr.copy()])

        if info["exploit"]:
            exploit = True
        if info["clean_success"] and not exploit:
            if not ever_succ:
                ever_succ = True
                first_succ_step = steps
            steps_after_succ += 1
            if steps_after_succ >= hold_after_succ:
                break
        if term or trunc:
            break

    return frames, {
        "clean_success": bool(ever_succ and not exploit),
        "exploit": bool(exploit),
        "first_succ_step": int(first_succ_step),
        "steps": int(steps),
    }


def _load_real_demo_frames(
    real_dir: Path | None, task: str, n_target_frames: int, width: int, height: int
) -> tuple[list[np.ndarray] | None, str]:
    if real_dir is None or task not in TASK_REAL_CLIPS:
        return None, "REAL DEMO"
    fname, t_start, t_end, pill_txt = TASK_REAL_CLIPS[task]
    clip_path = real_dir / fname
    if not clip_path.is_file():
        return None, pill_txt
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
        return None, pill_txt
    arr = np.frombuffer(raw[: n_dec * frame_bytes], dtype=np.uint8).reshape(n_dec, height, width, 3)
    return [arr[min(i, n_dec - 1)].copy() for i in range(n_target_frames)], pill_txt


def _make_placeholder_pane(width: int, height: int, text: str) -> np.ndarray:
    im = Image.new("RGB", (width, height), (30, 41, 59))
    draw = ImageDraw.Draw(im)
    bb = draw.textbbox((0, 0), text, font=FONT_TITLE)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    draw.text(((width - tw) // 2, (height - th) // 2), text, font=FONT_TITLE, fill=(148, 163, 184))
    return np.asarray(im, dtype=np.uint8)


def _compose_side_by_side(left_rgb: np.ndarray, right_rgb: np.ndarray, task_label: str, right_done: bool) -> np.ndarray:
    full_w = PANE_W * 2 + 4
    full_h = PANE_H + HDR_H
    canvas = Image.new("RGB", (full_w, full_h), (15, 23, 42))
    canvas.paste(Image.fromarray(left_rgb), (0, HDR_H))
    canvas.paste(Image.fromarray(right_rgb), (PANE_W + 4, HDR_H))
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle([12, 8, 92, 30], radius=5, fill=(100, 116, 139))
    draw.text((22, 11), "BEFORE", font=FONT_PILL, fill=(255, 255, 255))
    tb = draw.textbbox((0, 0), task_label, font=FONT_TITLE)
    draw.text(((full_w - (tb[2] - tb[0])) // 2, 9), task_label, font=FONT_TITLE, fill=(248, 250, 252))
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


def _compose_three_col(
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    real_rgb: np.ndarray,
    task_label: str,
    after_done: bool,
    col3_pill: str = "REAL DEMO",
) -> np.ndarray:
    gap = 4
    full_w = PANE_W * 3 + gap * 2
    full_h = PANE_H + HDR_H
    canvas = Image.new("RGB", (full_w, full_h), (15, 23, 42))
    canvas.paste(Image.fromarray(before_rgb), (0, HDR_H))
    canvas.paste(Image.fromarray(after_rgb), (PANE_W + gap, HDR_H))
    canvas.paste(Image.fromarray(real_rgb), (PANE_W * 2 + gap * 2, HDR_H))
    draw = ImageDraw.Draw(canvas)

    draw.rounded_rectangle([12, 8, 92, 30], radius=5, fill=(100, 116, 139))
    draw.text((22, 11), "BEFORE", font=FONT_PILL, fill=(255, 255, 255))

    col2_x = PANE_W + gap
    draw.text((col2_x + 12, 9), task_label, font=FONT_TITLE, fill=(248, 250, 252))
    pill_color = (22, 163, 74) if after_done else (37, 99, 235)
    draw.rounded_rectangle([col2_x + PANE_W - 84, 8, col2_x + PANE_W - 10, 30], radius=5, fill=pill_color)
    draw.text((col2_x + PANE_W - 72, 11), "AFTER", font=FONT_PILL, fill=(255, 255, 255))

    col3_x = PANE_W * 2 + gap * 2
    c3_color = (217, 119, 6) if "REAL" in col3_pill else (100, 116, 139)
    tb = draw.textbbox((0, 0), col3_pill, font=FONT_PILL)
    pw = (tb[2] - tb[0]) + 22
    draw.rounded_rectangle([col3_x + PANE_W - pw - 10, 8, col3_x + PANE_W - 10, 30], radius=5, fill=c3_color)
    draw.text((col3_x + PANE_W - pw, 11), col3_pill, font=FONT_PILL, fill=(255, 255, 255))
    return np.asarray(canvas, dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render minimal OmniReset Before/After and 3-col Real videos.")
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "results" / "omnireset_checkpoints")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "videos")
    parser.add_argument("--real-demos-dir", type=Path, default=None)
    parser.add_argument("--tasks", nargs="+", default=list(ALL5_TASKS), choices=list(ALL5_TASKS))
    parser.add_argument("--calibrated", action="store_true", help="Render on Stage-2 SysID calibrated dynamics")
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
        best_path = tdir / "best_model.pt"
        untrained_path = tdir / "untrained_model.pt"
        if not best_path.is_file():
            print(f"[SKIP] {task}: missing {best_path}", flush=True)
            continue

        env = OmniResetEnv(task, reset_mode="eval", simplified_dynamics=(not args.calibrated))
        renderer = mujoco.Renderer(env.model, height=PANE_H, width=PANE_W)
        cam = _make_cam(task)

        best_policy, _ = load_policy_checkpoint(best_path, device="cpu")
        untrained_policy, _ = load_policy_checkpoint(untrained_path, device="cpu") if untrained_path.is_file() else load_policy_checkpoint(best_path, device="cpu")

        after_frs, after_info = _rollout_frames(env, best_policy, renderer, cam, seed=args.seed)
        before_frs, before_info = _rollout_frames(
            env, untrained_policy, renderer, cam, seed=args.seed, max_steps=after_info["steps"] + 5, hold_after_succ=0
        )

        n_fr = len(after_frs)
        label = TASK_LABELS[task]
        done_frame_start = after_info["first_succ_step"] * 3 if after_info["clean_success"] else n_fr + 1
        task_ba: list[np.ndarray] = []
        task_show: list[np.ndarray] = []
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

        if args.real_demos_dir is not None:
            target_len = 135  # 4.5s @ 30fps
            real_frs, col3_pill = _load_real_demo_frames(args.real_demos_dir, task, target_len, PANE_W, PANE_H)
            if real_frs is None:
                ph = _make_placeholder_pane(PANE_W, PANE_H, "No Public RGB Clip")
                real_frs = [ph] * target_len
                col3_pill = "SIM ONLY"
            task_3col: list[np.ndarray] = []
            for k in range(target_len):
                u = float(k) / float(max(1, target_len - 1))
                sim_i = min(n_fr - 1, int(round(u * (n_fr - 1))))
                l_fr = before_frs[min(sim_i, len(before_frs) - 1)]
                r_fr = after_frs[sim_i]
                task_3col.append(_compose_three_col(l_fr, r_fr, real_frs[k], label, sim_i >= done_frame_start, col3_pill))
            _encode_mp4(task_3col, args.out_dir / f"{idx:02d}_{task}_before_after_real.mp4", PANE_W * 3 + 8, PANE_H + HDR_H, fps=FPS)
            per_task_3col_frames.append(task_3col)

        strip = Image.new("RGB", (PANE_W * 5, PANE_H + HDR_H), (15, 23, 42))
        for j, frac in enumerate((0.0, 0.25, 0.50, 0.75, 0.99)):
            fi = min(len(task_show) - 1, int(frac * (len(task_show) - 1)))
            strip.paste(Image.fromarray(task_show[fi]), (j * PANE_W, 0))
        qa_rows.append(strip)

        report[task] = {"before": before_info, "after": after_info, "video": str(per_task_path)}
        print(
            f"[{task:12s}] BEFORE succ={before_info['clean_success']} | "
            f"AFTER succ={after_info['clean_success']} exploit={after_info['exploit']} first_succ={after_info['first_succ_step']}",
            flush=True,
        )
        renderer.close()
        env.close()

    if ba_reel:
        n_tasks = len(per_task_ba_frames)
        prefix = f"all{n_tasks}"
        _encode_mp4(ba_reel, args.out_dir / f"{prefix}_omnireset_before_after.mp4", PANE_W * 2 + 4, PANE_H + HDR_H, fps=FPS)
        _encode_mp4(showcase_reel, args.out_dir / f"{prefix}_omnireset_rl_showcase.mp4", PANE_W, PANE_H + HDR_H, fps=FPS)

        if len(per_task_3col_frames) >= 2:
            n3 = len(per_task_3col_frames)
            row_w3 = PANE_W * 3 + 8
            row_h3 = PANE_H + HDR_H
            # Sequential reel + stacked grid for all rendered tasks
            reel3 = [fr for frs in per_task_3col_frames for fr in frs]
            _encode_mp4(reel3, args.out_dir / f"all{n3}_before_after_real_reel.mp4", row_w3, row_h3, fps=FPS)

            scale3 = 0.84 if n3 <= 3 else 0.52
            sw3 = int(round(row_w3 * scale3)) // 2 * 2
            sh3 = int(round(row_h3 * scale3)) // 2 * 2
            max_len3 = max(len(frs) for frs in per_task_3col_frames)
            grid3_frames: list[np.ndarray] = []
            for k in range(max_len3):
                canvas = Image.new("RGB", (sw3, sh3 * n3), (15, 23, 42))
                for r_i, frs in enumerate(per_task_3col_frames):
                    im = Image.fromarray(frs[min(k, len(frs) - 1)]).resize((sw3, sh3), Image.Resampling.LANCZOS)
                    canvas.paste(im, (0, r_i * sh3))
                grid3_frames.append(np.asarray(canvas, dtype=np.uint8))
            _encode_mp4(grid3_frames, args.out_dir / f"before_after_real_{n3}_side_by_side.mp4", sw3, sh3 * n3, fps=FPS)
            print(f"Saved 3-col BEFORE|AFTER|REAL reel + stacked grid ({n3} tasks)", flush=True)

    if qa_rows:
        qa = Image.new("RGB", (PANE_W * 5, (PANE_H + HDR_H) * len(qa_rows)), (15, 23, 42))
        for r_i, row in enumerate(qa_rows):
            qa.paste(row, (0, r_i * (PANE_H + HDR_H)))
        qa.save(args.out_dir / "all5_omnireset_qa_sheet.png")

    (args.out_dir / "omnireset_render_summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

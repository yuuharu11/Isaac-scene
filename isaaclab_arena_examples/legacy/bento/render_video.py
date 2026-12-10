# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Render recorded USD geometry and PhysX poses with a CUDA rasterizer."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from isaaclab_arena_examples.library.common.cuda_renderer import CudaRenderer


def parse_args() -> argparse.Namespace:
    """Parse the capture directory and movie settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--camera", choices=("overview", "bento", "robot"), default="overview")
    parser.add_argument("--save-frames", action="store_true", help="Save every encoded frame as a PNG.")
    parser.add_argument("--preview-only", action="store_true", help="Render the first and last captured states.")
    args = parser.parse_args()
    if args.width <= 0 or args.height <= 0 or args.width % 2 or args.height % 2:
        parser.error("--width and --height must be positive even integers.")
    if not math.isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps must be positive and finite.")
    if args.camera == "robot" and not args.preview_only:
        parser.error("--camera robot requires --preview-only.")
    return args


def run(args: argparse.Namespace) -> None:
    """Render capture previews, optional frame images, and an H.264 movie.

    Args:
        args: Parsed capture path and output settings.
    """
    import numpy as np

    from PIL import Image

    scene_path = args.capture_dir / "scene.npz"
    assert scene_path.is_file(), f"Capture geometry is missing: {scene_path}"
    with np.load(scene_path, allow_pickle=False) as scene:
        poses = scene["poses"]
        times = scene["times"]
        assert len(poses) > 0 and len(poses) == len(times), "Capture poses and times must match."
        renderer = CudaRenderer(scene, args.width, args.height, args.camera)
        first = renderer.render(poses[0])
        if args.camera == "robot":
            image_path = args.capture_dir / "preview-robot-logo.png"
            Image.fromarray(first).save(image_path)
            logo_metadata = {
                "source_frame": 0,
                "source_time": float(times[0]),
                "logo_body_id": renderer.logo_body_id,
                "camera_eye": renderer.camera_eye,
                "camera_target": renderer.camera_target,
                "fov_y_degrees": renderer.fov,
                "logo_source": "recorded USD blue robot material geometry",
            }
            (args.capture_dir / "robot-logo.json").write_text(
                json.dumps(logo_metadata, indent=2) + "\n", encoding="utf-8"
            )
            print(f"Saved {image_path}", flush=True)
            return
        last = renderer.render(poses[-1])
        preview_prefix = "preview" if args.camera == "overview" else "preview-bento"
        Image.fromarray(first).save(args.capture_dir / f"{preview_prefix}-first.png")
        Image.fromarray(last).save(args.capture_dir / f"{preview_prefix}-last.png")
        plated_renderer = CudaRenderer(scene, args.width, args.height, "plated")
        Image.fromarray(plated_renderer.render(poses[-1])).save(args.capture_dir / "plated-bento.png")
        del plated_renderer
        if args.preview_only:
            print(f"Saved first/last previews in {args.capture_dir}", flush=True)
            return

        try:
            import imageio_ffmpeg
        except ImportError as exc:
            raise RuntimeError("MP4 encoding requires imageio-ffmpeg in this Python environment.") from exc
        output = args.output or args.capture_dir / ("bento.mp4" if args.camera == "overview" else "bento-closeup.mp4")
        output.parent.mkdir(parents=True, exist_ok=True)
        frame_dir = args.capture_dir / ("frames" if args.camera == "overview" else "frames-bento")
        if args.save_frames:
            frame_dir.mkdir(parents=True, exist_ok=True)
        writer = imageio_ffmpeg.write_frames(
            str(output),
            (args.width, args.height),
            fps=args.fps,
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            quality=8,
            macro_block_size=1,
            ffmpeg_log_level="error",
            output_params=["-movflags", "+faststart"],
        )
        writer.send(None)
        encoded = 0

        def append(pixels):
            nonlocal encoded
            if args.save_frames:
                Image.fromarray(pixels).save(frame_dir / f"frame_{encoded:06d}.png")
            writer.send(pixels)
            encoded += 1

        first_hold, last_hold = round(1.5 * args.fps), round(2 * args.fps)
        try:
            for _ in range(first_hold):
                append(first)
            for index, pose in enumerate(poses):
                append(first if index == 0 else last if index == len(poses) - 1 else renderer.render(pose))
                if index % 100 == 0 or index == len(poses) - 1:
                    print(f"Rendered {index + 1}/{len(poses)} captured states", flush=True)
            for _ in range(last_hold):
                append(last)
        finally:
            writer.close()
        capture_path = args.capture_dir / "capture.json"
        capture = json.loads(capture_path.read_text()) if capture_path.is_file() else {}
        interval = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
        sampling_fps = capture.get("sampling_fps", 1 / interval if interval > 0 else None)
        metadata = {
            "output": str(output),
            "renderer": "nvdiffrast_cuda",
            "geometry_source": "USD meshes and primitives",
            "state_source": "recorded PhysX body poses",
            "fps": args.fps,
            "frames": encoded,
            "width": args.width,
            "height": args.height,
            "duration_seconds": encoded / args.fps,
            "source_frames": len(poses),
            "source_sampling_fps": sampling_fps,
            "source_time_start": float(times[0]),
            "source_time_end": float(times[-1]),
            "playback_speed": args.fps / sampling_fps if sampling_fps else None,
            "first_hold_seconds": first_hold / args.fps,
            "last_hold_seconds": last_hold / args.fps,
            "camera_mode": args.camera,
            "camera_eye": renderer.camera_eye,
            "camera_target": renderer.camera_target,
            "fov_y_degrees": renderer.fov,
            "shading": "Lambert diffuse, Blinn-Phong specular, and filtered directional shadow maps; no texture maps",
        }
        metadata_name = "video.json" if args.camera == "overview" else "video-bento.json"
        (args.capture_dir / metadata_name).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {output} ({encoded} frames)", flush=True)


if __name__ == "__main__":
    run(parse_args())

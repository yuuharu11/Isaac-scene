# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Render a measured Manmaru YOR library task run with a camera that follows the base."""

import argparse
import json
from pathlib import Path

from isaaclab_arena_examples.library.common.render_video import LibraryRenderer
from isaaclab_arena_examples.library.robots.manmaru_yor_robot import TORSO_BODY

LABELS = {
    "start": "Manmaru YOR (YOR base + 2x reBot B601) | {task}",
    "ready_arm": "Set the right arm to its work pose",
    "drive_to_shelf": "Drive to the bookcase",
    "drive_to_counter": "Drive to the circulation counter",
    "insert_jaws": "Slide the open jaws around the book",
    "grip": "Close the parallel gripper",
    "lift_book": "Lift the book",
    "pull_out": "Back away to pull the book off the shelf",
    "raise_to_carry": "Raise the lift to the carry height",
    "back_off": "Back away from the return box",
    "align_with_box": "Line up with the checkout box",
    "lower_into_box": "Lower the book into the checkout box",
    "lower_to_slot": "Lower the book to the empty slot",
    "insert_book": "Slide the book into the slot",
    "release": "Open the gripper",
    "withdraw": "Back the open jaws off the book",
    "stow_arm": "Fold the arm",
    "leave": "Move away",
    "done": "{done}",
}
TASK_TEXT = {
    "shelve": ("shelve a returned book", "Returned book is back on the shelf"),
    "fetch": ("fetch a requested book", "Requested book is waiting at the checkout box"),
}


def camera_track(scene, smooth=0.6):
    """Return per-frame eye and target positions behind and left of the base, low-pass filtered."""
    import numpy as np

    base = next(i for i, p in enumerate(scene["body_paths"]) if str(p).endswith("/base_footprint"))
    torso = next(i for i, p in enumerate(scene["body_paths"]) if str(p).endswith("/" + TORSO_BODY))
    raw = []
    for poses in scene["poses"]:
        bx, by = poses[base, :2]
        target = np.array([bx + 0.45, by - 0.05, 0.35 + 0.55 * poses[torso, 2]])
        raw.append(np.r_[target + [-2.35, -2.05, 1.05], target])
    raw = np.asarray(raw)
    times = scene["times"]
    filtered = raw.copy()
    for i in range(1, len(raw)):
        alpha = -np.expm1(-(times[i] - times[i - 1]) / smooth)
        filtered[i] = filtered[i - 1] + alpha * (raw[i] - filtered[i - 1])
    return filtered[:, :3], filtered[:, 3:]


def main():
    """Write phase stills and, unless --preview-only, a real-time MP4."""
    import imageio_ffmpeg
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_dir", type=Path)
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--times", type=float, nargs="*", default=[], help="Also save stills at these times (s).")
    args = parser.parse_args()
    directory = args.capture_dir
    report = json.loads((directory / "result.json").read_text())
    task = report["task"].split(":")[0]
    task_text = TASK_TEXT[task]
    fps = json.loads((directory / "capture.json").read_text())["sampling_fps"]
    width, height = 1280, 720
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
    with np.load(directory / "scene.npz", allow_pickle=False) as scene:
        renderer = LibraryRenderer(scene, width, height)
        renderer.fov = 52.0
        eyes, targets = camera_track(scene)
        torso = next(i for i, p in enumerate(scene["body_paths"]) if str(p).endswith("/" + TORSO_BODY))

        def frame(index):
            phase = str(scene["phases"][index])
            renderer.camera_eye, renderer.camera_target = eyes[index].tolist(), targets[index].tolist()
            renderer.set_camera()
            image = Image.fromarray(renderer.render(scene["poses"][index]))
            draw = ImageDraw.Draw(image)
            title = LABELS.get(phase, phase).format(task=task_text[0], done=task_text[1])
            if not report["success"]:
                title = "UNVERIFIED TRIAL | " + title
            text = (f"{title}\nMounting plate Z {scene['poses'][index, torso, 2]:.2f} m | "
                    f"t={scene['times'][index]:.1f}s | real time | friction grasp, measured PhysX poses\n"
                    "Base hovers 3 mm on root-velocity commands (holonomic swerve stand-in); wheels animated")
            draw.rectangle((0, height - 100, width, height), fill=(22, 29, 34))
            draw.multiline_text((14, height - 93), text, font=font, fill=(240, 244, 247), spacing=5)
            return np.asarray(image)

        for phase in dict.fromkeys(str(p) for p in scene["phases"]):
            index = int(np.flatnonzero(scene["phases"] == phase)[-1])
            Image.fromarray(frame(index)).save(directory / (phase + ".png"))
        for moment in args.times:
            index = int(np.argmin(np.abs(scene["times"] - moment)))
            Image.fromarray(frame(index)).save(directory / f"t{moment:05.1f}.png")
        if args.preview_only:
            return
        output = directory / f"manmaru-yor-{task}.mp4"
        writer = imageio_ffmpeg.write_frames(
            str(output), (width, height), fps=fps, codec="libx264", quality=8,
            pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=1,
            ffmpeg_log_level="error", output_params=["-movflags", "+faststart"],
        )
        writer.send(None)
        try:
            for index in range(len(scene["poses"])):
                writer.send(frame(index))
                if index % 300 == 0:
                    print(f"Rendered {index + 1}/{len(scene['poses'])}", flush=True)
        finally:
            writer.close()
        metadata = {"frames": len(scene["poses"]), "fps": fps, "width": width, "height": height,
                    "simulation_success": report["success"],
                    "renderer": "USD geometry and measured PhysX poses; CUDA rasterization, not RTX footage"}
        output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()

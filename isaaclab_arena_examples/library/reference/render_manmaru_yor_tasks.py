# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Render a measured Manmaru YOR library round with per-phase cameras and an overview inset."""

import argparse
import json
from pathlib import Path

from isaaclab_arena_examples.library.common.render_video import LibraryRenderer
from isaaclab_arena_examples.library.reference.manmaru_yor_library_scene import (
    CHECKOUT_BOOK,
    FETCH_BOOK,
    RETURN_BOX_BOOK,
    SHELVE_SLOT,
)
from isaaclab_arena_examples.library.robots.manmaru_yor_robot import TORSO_BODY

LABELS = {
    "start": "Manmaru YOR (YOR base + 2x reBot B601) | library round",
    "ready_arm": "Set the {arm} arm to its work pose",
    "drive_to_shelf": "Drive to the bookcase",
    "drive_to_counter": "Drive to the circulation counter",
    "insert_jaws": "Slide the open {arm} jaws around the book",
    "grip": "Close the {arm} gripper",
    "lift_book": "Lift the book",
    "pull_out": "Back away to pull the book off the shelf",
    "raise_to_carry": "Raise the lift to the carry height",
    "back_off": "Back away from the return box",
    "align_with_box": "Line up with the checkout box",
    "lower_into_box": "Lower the book into the checkout box",
    "lower_to_slot": "Lower the book to the empty slot",
    "insert_book": "Slide the book into the slot",
    "release": "Open the {arm} gripper",
    "withdraw": "Back the open jaws off the book",
    "stow_arm": "Fold the {arm} arm",
    "leave": "Move away",
    "done": "Returned book is shelved; requested book waits at the checkout box",
}
"""Caption for each phase (the part after the stage prefix)."""
STAGES = {"return": ("1/2 Shelve a returned book", "right"), "fetch": ("2/2 Fetch a requested book", "left")}
"""Caption prefix and working arm for each stage."""
CLOSE_UPS = {
    ("return", "counter"): (RETURN_BOX_BOOK, "right"),
    ("return", "shelf"): (SHELVE_SLOT, "right"),
    ("fetch", "shelf"): (FETCH_BOOK, "left"),
    ("fetch", "counter"): (CHECKOUT_BOOK, "left"),
}
"""Close-up subject and working arm for each stage and place."""
CLOSE_UP_PHASES = {"insert_jaws", "grip", "lift_book", "back_off", "pull_out", "lower_to_slot", "insert_book",
                   "release", "withdraw", "align_with_box", "lower_into_box"}
"""Phases shown by a fixed close-up camera; every other phase uses the chase camera."""
CAMERA_NAMES = {"chase": "chase camera", "counter": "counter camera", "shelf": "bookcase side camera"}
OVERVIEW = ((-2.3, -0.35, 3.7), (0.95, -0.35, 0.55), 58.0)
"""Overview inset eye, target and field of view."""
INSET = (400, 225)


def place(stage, step):
    """Return "counter" or "shelf" for a close-up phase of a stage."""
    if stage == "return":
        return "counter" if step in {"insert_jaws", "grip", "lift_book", "back_off"} else "shelf"
    return "shelf" if step in {"insert_jaws", "grip", "lift_book", "pull_out"} else "counter"


def close_up(stage, where):
    """Return eye, target and field of view of a fixed close-up camera."""
    import numpy as np

    subject, arm = CLOSE_UPS[(stage, where)]
    px, py, pz = subject
    away = -1.0 if arm == "right" else 1.0
    if where == "counter":
        # From behind the counter, offset away from the robot's mast so the gripper stays in view.
        eye = (1.75, py + 0.35 * away, pz + 0.58)
        target = (px - 0.10, py, pz + 0.02)
    else:
        # Beside the bookcase front, looking along the shelf at the slot.
        eye = (px - 0.70, py + 0.95 * away, pz + 0.45)
        target = (px - 0.15, py, pz - 0.03)
    return np.array(eye), np.array(target), 46.0


def camera_plan(scene, smooth=0.6):
    """Return per-frame eye, target, field of view and camera name; the chase camera is low-pass filtered."""
    import numpy as np

    base = next(i for i, p in enumerate(scene["body_paths"]) if str(p).endswith("/base_footprint"))
    torso = next(i for i, p in enumerate(scene["body_paths"]) if str(p).endswith("/" + TORSO_BODY))
    times = scene["times"]
    eyes, targets, fovs, names = [], [], [], []
    previous = None
    for index, poses in enumerate(scene["poses"]):
        phase = str(scene["phases"][index])
        stage, _, step = phase.rpartition("/")
        if stage and step in CLOSE_UP_PHASES:
            name = place(stage, step)
            eye, target, fov = close_up(stage, name)
        else:
            name = "chase"
            bx, by = poses[base, :2]
            target = np.array([bx + 0.45, by - 0.05, 0.35 + 0.55 * poses[torso, 2]])
            raw = np.r_[target + [-2.35, -2.05, 1.05], target]
            if previous == "chase":
                alpha = -np.expm1(-(times[index] - times[index - 1]) / smooth)
                raw = np.r_[eyes[-1], targets[-1]] + alpha * (raw - np.r_[eyes[-1], targets[-1]])
            eye, target, fov = raw[:3], raw[3:], 52.0
        eyes.append(np.asarray(eye, dtype=float))
        targets.append(np.asarray(target, dtype=float))
        fovs.append(fov)
        names.append(name)
        previous = name
    return eyes, targets, fovs, names


def caption(phase):
    """Return the caption for a phase name such as "fetch/grip"."""
    stage, _, step = phase.rpartition("/")
    if not stage:
        return LABELS.get(step, step)
    title, arm = STAGES[stage]
    return f"{title} | " + LABELS.get(step, step).format(arm=arm)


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
    fps = json.loads((directory / "capture.json").read_text())["sampling_fps"]
    width, height = 1280, 720
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    with np.load(directory / "scene.npz", allow_pickle=False) as scene:
        renderer = LibraryRenderer(scene, width, height)
        overview = LibraryRenderer(scene, *INSET)
        overview.mobile_index = None
        overview.camera_eye, overview.camera_target = list(OVERVIEW[0]), list(OVERVIEW[1])
        overview.fov = OVERVIEW[2]
        overview.set_camera()
        eyes, targets, fovs, names = camera_plan(scene)
        torso = next(i for i, p in enumerate(scene["body_paths"]) if str(p).endswith("/" + TORSO_BODY))

        def frame(index):
            phase = str(scene["phases"][index])
            renderer.camera_eye, renderer.camera_target = eyes[index].tolist(), targets[index].tolist()
            renderer.fov = fovs[index]
            renderer.set_camera()
            image = Image.fromarray(renderer.render(scene["poses"][index]))
            inset = Image.fromarray(overview.render(scene["poses"][index]))
            x0, y0 = width - INSET[0] - 12, 12
            draw = ImageDraw.Draw(image)
            draw.rectangle((x0 - 3, y0 - 3, x0 + INSET[0] + 2, y0 + INSET[1] + 2), fill=(22, 29, 34))
            image.paste(inset, (x0, y0))
            draw.text((x0 + 6, y0 + INSET[1] - 22), "overview", font=small, fill=(240, 244, 247))
            draw.rectangle((12, 12, 12 + 8 + small.getlength(CAMERA_NAMES[names[index]]), 36), fill=(22, 29, 34))
            draw.text((16, 15), CAMERA_NAMES[names[index]], font=small, fill=(240, 244, 247))
            title = caption(phase)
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
            Image.fromarray(frame(index)).save(directory / (phase.replace("/", "-") + ".png"))
        for moment in args.times:
            index = int(np.argmin(np.abs(scene["times"] - moment)))
            Image.fromarray(frame(index)).save(directory / f"t{moment:05.1f}.png")
        if args.preview_only:
            return
        output = directory / "manmaru-yor-library-round.mp4"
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

# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Render a measured Manmaru YOR two-arm shelving run as a multi-camera video.

The main view switches between a chase camera and fixed close-ups per phase. Side panels show a room overview,
a camera on the mast between the arms looking down at the work area, and a wrist camera on each gripper.
"""

import argparse
import json
from pathlib import Path

from isaaclab_arena_examples.library.common.render_video import LibraryRenderer
from isaaclab_arena_examples.library.reference.manmaru_yor_library_scene import (
    GAP_LOW,
    GAP_WIDTH,
    SHELVE_SLOT,
    TROLLEY_BOOK,
)
from isaaclab_arena_examples.library.robots.manmaru_yor_robot import TORSO_BODY

LABELS = {
    "start": "Manmaru YOR (YOR base + 2x reBot B601) | two-arm shelving from a book trolley",
    "ready_arm": "Set the {arm} arm to its work pose",
    "drive_to_trolley": "Drive to the book trolley",
    "insert_jaws": "Slide the open {arm} jaws around the book",
    "grip": "Close the {arm} gripper",
    "lift_book": "Lift the book clear of the trolley",
    "back_off": "Back away from the trolley",
    "tuck_book": "Tuck the held book in close to the body",
    "drive_to_gap": "Drive to the gap: too narrow for the held book",
    "insert_paddle": "Slide the closed {arm} gripper into the gap",
    "push_books": "Push the loose books aside to widen the gap",
    "withdraw": "Back the {arm} gripper out of the shelf",
    "stow_arm": "Fold the {arm} arm",
    "untuck_book": "Bring the book back to the work pose",
    "lower_to_slot": "Lower the book to the shelf",
    "align_with_gap": "Line the book up with the widened gap",
    "insert_book": "Slide the book into the gap",
    "release": "Open the {arm} gripper",
    "leave": "Move away",
    "done": "Book shelved: the left arm made room, the right arm put it in",
}
"""Caption for each phase (the part after the stage prefix)."""
STAGES = {
    "pick": ("1/3 Take the book from the trolley", "right"),
    "gap": ("2/3 Widen the gap", "left"),
    "shelve": ("3/3 Shelve the book", "right"),
}
"""Caption prefix and working arm of each stage."""
GAP_Y = GAP_LOW + GAP_WIDTH / 2
CLOSE_UPS = {
    "trolley": ((1.70, TROLLEY_BOOK[1] - 0.35, TROLLEY_BOOK[2] + 0.58), (TROLLEY_BOOK[0] - 0.08, TROLLEY_BOOK[1], 0.95)),
    "gap": ((0.95, GAP_Y + 0.42, 1.42), (1.33, GAP_Y + 0.02, 0.93)),
    "slot": ((0.95, SHELVE_SLOT[1] - 0.40, 1.42), (1.33, SHELVE_SLOT[1], 0.93)),
}
"""Eye and target of the fixed close-up cameras."""
CLOSE_UP_PHASES = {
    "pick/insert_jaws": "trolley", "pick/grip": "trolley", "pick/lift_book": "trolley", "pick/back_off": "trolley",
    "gap/insert_paddle": "gap", "gap/push_books": "gap", "gap/withdraw": "gap",
    "shelve/align_with_gap": "slot", "shelve/insert_book": "slot", "shelve/release": "slot",
    "shelve/withdraw": "slot",
}
"""Phases shown by a close-up; every other phase uses the chase camera."""
CAMERA_NAMES = {"chase": "chase camera", "trolley": "trolley camera", "gap": "gap camera", "slot": "shelf camera"}
OVERVIEW = ((-2.3, -0.35, 3.7), (0.95, -0.35, 0.55), 58.0)
"""Overview eye, target and field of view."""
WIDTH, HEIGHT = 1280, 720
MAIN = (0, 0, 960, 540)
PANELS = {
    "overview": (960, 0, 320, 270),
    "mast": (960, 270, 320, 270),
    "left_wrist": (0, 540, 320, 180),
    "right_wrist": (320, 540, 320, 180),
}
"""Panel positions and sizes (x, y, width, height) in the frame."""
PANEL_TITLES = {"overview": "overview", "mast": "mast camera (between the arms)", "left_wrist": "left wrist camera",
                "right_wrist": "right wrist camera"}


def body_index(scene, suffix):
    """Return the index of the captured body whose path ends with suffix."""
    return next(i for i, p in enumerate(scene["body_paths"]) if str(p).endswith("/" + suffix))


def main_cameras(scene, smooth=0.6):
    """Return per-frame eye, target, field of view and camera name; the chase camera is low-pass filtered."""
    import numpy as np

    base, torso = body_index(scene, "base_footprint"), body_index(scene, TORSO_BODY)
    times = scene["times"]
    eyes, targets, fovs, names = [], [], [], []
    for index, poses in enumerate(scene["poses"]):
        name = CLOSE_UP_PHASES.get(str(scene["phases"][index]), "chase")
        if name == "chase":
            bx, by = poses[base, :2]
            target = np.array([bx + 0.45, by - 0.05, 0.35 + 0.55 * poses[torso, 2]])
            raw = np.r_[target + [-2.35, -2.05, 1.05], target]
            if names and names[-1] == "chase":
                alpha = -np.expm1(-(times[index] - times[index - 1]) / smooth)
                previous = np.r_[eyes[-1], targets[-1]]
                raw = previous + alpha * (raw - previous)
            eye, target, fov = raw[:3], raw[3:], 52.0
        else:
            eye, target = map(np.array, CLOSE_UPS[name])
            fov = 46.0
        eyes.append(np.asarray(eye, dtype=float))
        targets.append(np.asarray(target, dtype=float))
        fovs.append(fov)
        names.append(name)
    return eyes, targets, fovs, names


def robot_cameras(scene, poses):
    """Return eye and target of the mast camera and both wrist cameras for one frame of body poses."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    plate = poses[body_index(scene, "mounting_plate"), :3]
    cameras = {"mast": (plate + [0.02, 0.0, 0.42], plate + [0.62, 0.0, -0.10])}
    for side in ("left", "right"):
        link = poses[body_index(scene, f"{side}_link6")]
        approach = Rotation.from_quat(link[3:7]).apply([0.0, 0.0, 1.0])
        eye = link[:3] + 0.02 * approach + [0.0, 0.0, 0.075]
        target = link[:3] + 0.27 * approach
        if abs((target - eye)[2]) > 0.95 * np.linalg.norm(target - eye):
            target = target + [0.05, 0.0, 0.0]
        cameras[f"{side}_wrist"] = (eye, target)
    return cameras


def caption(phase):
    """Return the caption for a phase name such as "gap/push_books"."""
    stage, _, step = phase.rpartition("/")
    if not stage:
        return LABELS.get(step, step)
    title, arm = STAGES[stage]
    return f"{title} ({arm} arm) | " + LABELS.get(step, step).format(arm=arm)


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
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 19)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    with np.load(directory / "scene.npz", allow_pickle=False) as scene:
        main_view = LibraryRenderer(scene, MAIN[2], MAIN[3])
        panels = {}
        for name, (_, _, w, h) in PANELS.items():
            panels[name] = LibraryRenderer(scene, w, h)
            panels[name].mobile_index = None
            panels[name].fov = 58.0 if name == "overview" else 72.0
        panels["overview"].camera_eye, panels["overview"].camera_target = list(OVERVIEW[0]), list(OVERVIEW[1])
        panels["overview"].set_camera()
        eyes, targets, fovs, names = main_cameras(scene)
        torso = body_index(scene, TORSO_BODY)

        def label(draw, x, y, text):
            draw.rectangle((x, y, x + 8 + small.getlength(text), y + 20), fill=(22, 29, 34))
            draw.text((x + 4, y + 2), text, font=small, fill=(240, 244, 247))

        def frame(index):
            poses = scene["poses"][index]
            image = Image.new("RGB", (WIDTH, HEIGHT), (22, 29, 34))
            main_view.camera_eye, main_view.camera_target = eyes[index].tolist(), targets[index].tolist()
            main_view.fov = fovs[index]
            main_view.set_camera()
            image.paste(Image.fromarray(main_view.render(poses)), MAIN[:2])
            for name, (eye, target) in robot_cameras(scene, poses).items():
                panels[name].camera_eye, panels[name].camera_target = list(eye), list(target)
                panels[name].set_camera()
            for name, (x, y, _, _) in PANELS.items():
                image.paste(Image.fromarray(panels[name].render(poses)), (x, y))
            draw = ImageDraw.Draw(image)
            for name, (x, y, w, h) in PANELS.items():
                draw.rectangle((x, y, x + w - 1, y + h - 1), outline=(22, 29, 34), width=2)
                label(draw, x + 6, y + 6, PANEL_TITLES[name])
            label(draw, 8, 8, CAMERA_NAMES[names[index]])
            phase = str(scene["phases"][index])
            title = caption(phase)
            if not report["success"]:
                title = "UNVERIFIED TRIAL | " + title
            stage, step = title.split(" | ", 1) if " | " in title else (title, "")
            text = (f"{stage}\n{step}\nMounting plate Z {poses[torso, 2]:.2f} m | t={scene['times'][index]:.1f}s | "
                    "real time\nFriction grasp, measured PhysX poses\n"
                    "Base hovers 3 mm on root-velocity commands;\nswerve wheels animated")
            draw.multiline_text((656, 548), text, font=font, fill=(240, 244, 247), spacing=4)
            return np.asarray(image)

        for phase in dict.fromkeys(str(p) for p in scene["phases"]):
            index = int(np.flatnonzero(scene["phases"] == phase)[-1])
            Image.fromarray(frame(index)).save(directory / (phase.replace("/", "-") + ".png"))
        for moment in args.times:
            index = int(np.argmin(np.abs(scene["times"] - moment)))
            Image.fromarray(frame(index)).save(directory / f"t{moment:05.1f}.png")
        if args.preview_only:
            return
        output = directory / "manmaru-yor-two-arm-shelving.mp4"
        writer = imageio_ffmpeg.write_frames(
            str(output), (WIDTH, HEIGHT), fps=fps, codec="libx264", quality=8,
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
        metadata = {"frames": len(scene["poses"]), "fps": fps, "width": WIDTH, "height": HEIGHT,
                    "simulation_success": report["success"],
                    "renderer": "USD geometry and measured PhysX poses; CUDA rasterization, not RTX footage"}
        output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()

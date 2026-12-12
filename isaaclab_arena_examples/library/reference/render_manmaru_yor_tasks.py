# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Render a measured Manmaru YOR library task run as a multi-camera video, one video per task.

The main view switches between a chase camera and fixed close-ups per phase, cross-fading at each cut. Side panels
show a camera on the mast between the arms looking down at the work area and a wrist camera on each gripper.
"""

import argparse
import json
from pathlib import Path

from isaaclab_arena_examples.library.common.render_video import LibraryRenderer
from isaaclab_arena_examples.library.reference.manmaru_yor_library_scene import (
    CHECKOUT_BOOK,
    DENSE_SLOT,
    FAR_BOOK,
    FLUSH_BOOK,
    GAP_LOW,
    GAP_WIDTH,
    LOW_BOOK,
    SHELVE_SLOT,
    TROLLEY_BOOK,
)
from isaaclab_arena_examples.library.reference.manmaru_yor_library_tasks import TASKS
from isaaclab_arena_examples.library.robots.manmaru_yor_robot import TORSO_BODY

GAP_Y = GAP_LOW + GAP_WIDTH / 2


def fetch_shot(book, low=False):
    """Return eye and target of a close-up beside a requested book on its shelf."""
    x, y, z = book
    if low:
        return (x - 0.55, y - 0.55, z + 0.55), (x - 0.10, y, z + 0.02)
    return (x - 0.40, y - 0.45, z + 0.45), (x - 0.05, y, z - 0.02)


BOX_SHOT = ((CHECKOUT_BOOK[0] - 0.50, CHECKOUT_BOOK[1] - 0.60, 1.45), (CHECKOUT_BOOK[0], CHECKOUT_BOOK[1], 0.95))
FETCH_PHASES = {
    "fetch/ready_arm": "shelf",
    "fetch/reach": "shelf",
    "fetch/slide_in_blades": "shelf",
    "fetch/grip": "shelf",
    "fetch/pull_out": "shelf",
    "fetch/raise_book": "shelf",
    "checkout/reach_over_box": "box",
    "checkout/lower_book": "box",
    "checkout/release": "box",
    "checkout/raise_jaws": "box",
}
SHOTS = {
    "shelve": {
        "stages": {
            "pick": "1/3  Take the book from the trolley",
            "gap": "2/3  Widen the gap with the left arm",
            "shelve": "3/3  Shelve the book with the right arm",
        },
        "close_ups": {
            "trolley": ((0.40, TROLLEY_BOOK[1] - 0.95, 1.50), (0.72, TROLLEY_BOOK[1] + 0.05, 0.95)),
            "gap": ((0.95, GAP_Y + 0.42, 1.42), (1.33, GAP_Y + 0.02, 0.93)),
            "slot": ((0.95, SHELVE_SLOT[1] - 0.40, 1.42), (1.33, SHELVE_SLOT[1], 0.93)),
        },
        "phases": {
            "pick/ready_arm": "trolley",
            "pick/reach": "trolley",
            "pick/grip": "trolley",
            "pick/lift_book": "trolley",
            "pick/retract": "trolley",
            "gap/ready_arm": "gap",
            "gap/insert_paddle": "gap",
            "gap/push_books": "gap",
            "gap/withdraw": "gap",
            "shelve/set_height": "slot",
            "shelve/insert_book": "slot",
            "shelve/release": "slot",
            "shelve/withdraw": "slot",
        },
    },
    "shelve_spatula": {
        "stages": {
            "pick": "1/3  Slide the right BookFingers in beside the trolley book and take it",
            "gap": "2/3  Widen the gap with the closed left BookFingers",
            "shelve": "3/3  Slide the book into the gap on the BookFingers",
        },
        "close_ups": {
            "trolley": ((0.40, TROLLEY_BOOK[1] - 0.95, 1.50), (0.72, TROLLEY_BOOK[1] + 0.05, 0.95)),
            "gap": ((0.95, GAP_Y + 0.42, 1.42), (1.33, GAP_Y + 0.02, 0.93)),
            "slot": ((0.95, SHELVE_SLOT[1] - 0.40, 1.42), (1.33, SHELVE_SLOT[1], 0.93)),
        },
        "phases": {
            "pick/ready_arm": "trolley",
            "pick/reach": "trolley",
            "pick/grip": "trolley",
            "pick/lift_book": "trolley",
            "pick/retract": "trolley",
            "gap/ready_arm": "gap",
            "gap/insert_blade": "gap",
            "gap/push_books": "gap",
            "gap/release_books": "gap",
            "gap/withdraw": "gap",
            "shelve/set_height": "slot",
            "shelve/insert_book": "slot",
            "shelve/release": "slot",
            "shelve/withdraw": "slot",
        },
    },
    "shelve_spatula_hold": {
        "stages": {
            "pick": "1/3  Open the left BookFingers in the trolley gap, draw the book out with the right pair",
            "gap": "2/3  Push the loose books back with the closed left BookFingers and hold them",
            "shelve": "3/3  Lower the book into the held gap, then let go",
        },
        "close_ups": {
            "trolley": ((0.40, TROLLEY_BOOK[1] - 0.95, 1.50), (0.72, TROLLEY_BOOK[1] + 0.05, 0.95)),
            "gap": ((0.95, DENSE_SLOT[1] + 0.42, 1.42), (1.33, DENSE_SLOT[1] + 0.02, 0.93)),
            "slot": ((0.95, DENSE_SLOT[1] - 0.40, 1.42), (1.33, DENSE_SLOT[1], 0.93)),
        },
        "phases": {
            "pick/ready_paddle": "trolley",
            "pick/insert_paddle": "trolley",
            "pick/open_gap": "trolley",
            "pick/release_books": "trolley",
            "pick/withdraw_hand": "trolley",
            "pick/pull_out": "trolley",
            "pick/ready_arm": "trolley",
            "pick/reach": "trolley",
            "pick/grip": "trolley",
            "pick/lift_book": "trolley",
            "pick/retract": "trolley",
            "gap/ready_arm": "gap",
            "gap/insert_blade": "gap",
            "gap/push_books": "gap",
            "shelve/untuck_book": "slot",
            "shelve/reach_over_gap": "slot",
            "shelve/lower_book": "slot",
            "shelve/release": "slot",
            "shelve/withdraw": "slot",
            "gap/release_books": "gap",
            "gap/withdraw": "gap",
        },
    },
    "fetch_far": {
        "stages": {
            "fetch": "1/3  Take the requested book from the far bookcase",
            "carry": "2/3  Carry it to the counter",
            "checkout": "3/3  Stand it in the checkout box",
        },
        "close_ups": {"shelf": fetch_shot(FAR_BOOK), "box": BOX_SHOT},
        "phases": FETCH_PHASES,
    },
    "fetch_low": {
        "stages": {
            "fetch": "1/3  Take the requested book from the bottom shelf",
            "carry": "2/3  Carry it to the counter",
            "checkout": "3/3  Stand it in the checkout box",
        },
        "close_ups": {"shelf": fetch_shot(LOW_BOOK, low=True), "box": BOX_SHOT},
        "phases": FETCH_PHASES,
    },
    "fetch_spatula": {
        "stages": {
            "gap": "1/4  Widen the narrow gap with the closed left BookFingers",
            "fetch": "2/4  Slide the right BookFingers beside the book and draw it out",
            "carry": "3/4  Carry it to the counter",
            "checkout": "4/4  Stand it in the checkout box",
        },
        "close_ups": {"shelf": fetch_shot(FLUSH_BOOK), "box": BOX_SHOT},
        "phases": {
            "gap/ready_arm": "shelf",
            "gap/insert_blade": "shelf",
            "gap/push_books": "shelf",
            "gap/release_books": "shelf",
            "gap/withdraw": "shelf",
            **FETCH_PHASES,
        },
    },
}
"""Per task: stage titles, eye and target of the fixed close-ups, and the phases each close-up shows.

Every phase without a close-up uses the chase camera.
"""
CUT_FADE_S = 0.4
"""Cross-fade length of the main view at a camera cut."""
WIDTH, HEIGHT = 1280, 720
MAIN = (0, 0, 960, 720)
PANELS = {"mast": (960, 0, 320, 240), "left_wrist": (960, 240, 320, 240), "right_wrist": (960, 480, 320, 240)}
"""Panel positions and sizes (x, y, width, height) in the frame."""
PANEL_TITLES = {"mast": "mast camera", "left_wrist": "left wrist", "right_wrist": "right wrist"}
BACKGROUND = (0.42, 0.40, 0.37)
"""Linear colour behind the open sides of the room, close to the walls instead of a bright void."""


def body_index(scene, suffix):
    """Return the index of the captured body whose path ends with suffix."""
    return next(i for i, p in enumerate(scene["body_paths"]) if str(p).endswith("/" + suffix))


def main_cameras(scene, shots, smooth=0.6):
    """Return per-frame eye, target, field of view and camera name; the chase camera is low-pass filtered."""
    import numpy as np

    base, torso = body_index(scene, "base_footprint"), body_index(scene, TORSO_BODY)
    times = scene["times"]
    eyes, targets, fovs, names = [], [], [], []
    for index, poses in enumerate(scene["poses"]):
        name = shots["phases"].get(str(scene["phases"][index]), "chase")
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
            eye, target = map(np.array, shots["close_ups"][name])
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
        # Sit just past the gripper housing so only the jaw tips stay in the lower edge of the view.
        eye = link[:3] + 0.07 * approach + [0.0, 0.0, 0.06]
        target = link[:3] + 0.40 * approach - [0.0, 0.0, 0.03]
        if abs((target - eye)[2]) > 0.95 * np.linalg.norm(target - eye):
            target = target + [0.05, 0.0, 0.0]
        cameras[f"{side}_wrist"] = (eye, target)
    return cameras


def stage_title(stages, phase):
    """Return the short stage title for a phase name such as "gap/push_books", or "" outside the stages."""
    return stages.get(phase.partition("/")[0], "") if "/" in phase else ""


def main():
    """Write phase stills and, unless --preview-only, a real-time MP4."""
    import numpy as np

    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_dir", type=Path)
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--times", type=float, nargs="*", default=[], help="Also save stills at these times (s).")
    args = parser.parse_args()
    directory = args.capture_dir
    report = json.loads((directory / "result.json").read_text())
    task = report.get("task_name", "shelve")
    shots = SHOTS[task]
    fps = json.loads((directory / "capture.json").read_text())["sampling_fps"]
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    with np.load(directory / "scene.npz", allow_pickle=False) as scene:
        main_view = LibraryRenderer(scene, MAIN[2], MAIN[3])
        main_view.mobile_index = None
        panels = {}
        for name, (_, _, w, h) in PANELS.items():
            panels[name] = LibraryRenderer(scene, w, h)
            panels[name].mobile_index = None
            panels[name].fov = 70.0
        for renderer in (main_view, *panels.values()):
            renderer.background = renderer.torch.tensor(BACKGROUND, device="cuda")
        eyes, targets, fovs, names = main_cameras(scene, shots)
        cuts = [i for i in range(1, len(names)) if names[i] != names[i - 1]]
        fade = max(1, round(CUT_FADE_S * fps))

        def label(draw, x, y, text, typeface=small, pad=4):
            box = draw.textbbox((x + pad, y + pad), text, font=typeface)
            draw.rounded_rectangle((x, y, box[2] + pad, box[3] + pad), radius=4, fill=(20, 24, 28))
            draw.text((x + pad, y + pad), text, font=typeface, fill=(238, 241, 244))

        def main_image(camera, poses):
            main_view.camera_eye, main_view.camera_target = eyes[camera].tolist(), targets[camera].tolist()
            main_view.fov = fovs[camera]
            main_view.set_camera()
            return main_view.render(poses).astype(np.float32)

        def frame(index):
            poses = scene["poses"][index]
            image = Image.new("RGB", (WIDTH, HEIGHT), (20, 24, 28))
            view = main_image(index, poses)
            cut = max((c for c in cuts if c <= index), default=None)
            if cut is not None and index - cut < fade:
                weight = (index - cut + 1) / (fade + 1)
                view = weight * view + (1 - weight) * main_image(cut - 1, poses)
            image.paste(Image.fromarray(view.round().astype(np.uint8)), MAIN[:2])
            for name, (eye, target) in robot_cameras(scene, poses).items():
                panels[name].camera_eye, panels[name].camera_target = list(eye), list(target)
                panels[name].set_camera()
                x, y = PANELS[name][:2]
                image.paste(Image.fromarray(panels[name].render(poses)), (x, y))
            draw = ImageDraw.Draw(image)
            for name, (x, y, w, h) in PANELS.items():
                draw.rectangle((x, y, x + w - 1, y + h - 1), outline=(20, 24, 28), width=2)
                label(draw, x + 6, y + 6, PANEL_TITLES[name])
            title = stage_title(shots["stages"], str(scene["phases"][index]))
            if not report["success"]:
                title = "UNVERIFIED TRIAL  " + title
            if title:
                label(draw, 14, HEIGHT - 44, title, font, pad=7)
            return np.asarray(image)

        for phase in dict.fromkeys(str(p) for p in scene["phases"]):
            index = int(np.flatnonzero(scene["phases"] == phase)[-1])
            Image.fromarray(frame(index)).save(directory / (phase.replace("/", "-") + ".png"))
        for moment in args.times:
            index = int(np.argmin(np.abs(scene["times"] - moment)))
            Image.fromarray(frame(index)).save(directory / f"t{moment:05.1f}.png")
        if args.preview_only:
            return
        output = directory / (TASKS[task]["video"] + ".mp4")
        writer = imageio_ffmpeg.write_frames(
            str(output),
            (WIDTH, HEIGHT),
            fps=fps,
            codec="libx264",
            quality=8,
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            macro_block_size=1,
            ffmpeg_log_level="error",
            output_params=["-movflags", "+faststart"],
        )
        writer.send(None)
        try:
            for index in range(len(scene["poses"])):
                writer.send(frame(index))
                if index % 300 == 0:
                    print(f"Rendered {index + 1}/{len(scene['poses'])}", flush=True)
        finally:
            writer.close()
        metadata = {
            "frames": len(scene["poses"]),
            "fps": fps,
            "width": WIDTH,
            "height": HEIGHT,
            "simulation_success": report["success"],
            "renderer": "USD geometry and measured PhysX poses; CUDA rasterization, not RTX footage",
        }
        output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()

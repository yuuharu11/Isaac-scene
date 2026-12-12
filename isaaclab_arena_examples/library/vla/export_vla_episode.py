# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Pair raw observations with calibrated synthetic RGB from exactly matching measured poses."""

import argparse
import h5py
import hashlib
import json
import numpy as np
from pathlib import Path

FIXED_CAMERAS = {
    "shelf_a": ([0.4, 0.0, 1.8], [1.35, 0.0, 0.97], 62),
    "shelf_b": ([0.1, 1.05, 1.95], [1.35, 1.8, 1.65], 62),
}


def validate_alignment(raw, scene):
    """Validate complete command intervals and locate exact observation poses.

    Args:
        raw: Open raw HDF5 recording.
        scene: Loaded measured geometry/pose archive.

    Returns:
        Archive frame indices for each observation.
    """
    assert raw.attrs["schema"] == "library-vla-raw-v1"
    assert raw.attrs["status"] == "pending_images_and_verification", "Incomplete or failed raw recording."
    steps = raw["observations/step"][:]
    commands = raw["commands/step"][:]
    assert len(steps) >= 2 and steps[0] == 0, "At least one complete transition is required."
    assert np.array_equal(commands, np.arange(len(commands))), "Missing command intervals."
    assert np.all(np.diff(steps) == int(raw.attrs["observation_stride"])), "Missing observation boundaries."
    assert steps[-1] <= len(commands), "Observation extends beyond applied commands."
    times = scene["times"]
    assert len(times) and np.isfinite(times).all() and np.all(np.diff(times) > 0)
    indices = np.searchsorted(times, steps * float(raw.attrs["dt_s"]))
    assert np.all(indices < len(times)), "Observation image pose missing."
    assert np.allclose(times[indices], steps * float(raw.attrs["dt_s"]), atol=1e-9, rtol=0), "Pose timing mismatch."
    for group, count in (("observations", len(steps)), ("commands", len(commands))):

        def check(name, dataset):
            if isinstance(dataset, h5py.Dataset):
                assert len(dataset) == count, f"Incomplete {group}/{name}."
                if np.issubdtype(dataset.dtype, np.number):
                    assert np.isfinite(dataset[:]).all(), f"Nonfinite {group}/{name}."

        raw[group].visititems(check)
    return indices


def camera_calibration(renderer):
    """Return intrinsics and world-to-camera transform for top-down RGB pixel coordinates.

    Args:
        renderer: Fixed-camera library renderer after set_camera().

    Returns:
        Serializable OpenCV-style calibration with forward Z and down Y.
    """
    rotation = renderer.view_rotation.detach().cpu().numpy()
    rotation = np.diag([1.0, -1.0, -1.0]) @ rotation
    eye = renderer.eye.detach().cpu().numpy()
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = -rotation @ eye
    focal = renderer.height * float(renderer.focal) / 2
    return dict(
        width=renderer.width,
        height=renderer.height,
        intrinsics=[[focal, 0, renderer.width / 2], [0, focal, renderer.height / 2], [0, 0, 1]],
        world_to_camera=transform.tolist(),
        convention="Camera +X right, +Y down, +Z forward; pixel boundaries span [0,width] x [0,height]",
    )


def main():
    """Write a preview by default; export a complete candidate only with --export."""
    from PIL import Image

    from isaaclab_arena_examples.library.common.render_video import LibraryRenderer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_dir", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--export", action="store_true", help="Render all observations after reviewing a preview.")
    parser.add_argument("--preview-index", type=int, default=0)
    parser.add_argument("--start-step", type=int, default=0, help="First observation boundary to include.")
    parser.add_argument("--end-step", type=int, help="Last observation boundary to include (inclusive).")
    parser.add_argument("--instruction", required=True, help="Visible task description without simulator-only IDs.")
    args = parser.parse_args()
    assert not args.output_dir.exists(), "Choose a fresh output directory."
    result_bytes = (args.capture_dir / "result.json").read_bytes()
    report = json.loads(result_bytes)
    segment_path = args.capture_dir / "segment_verification.json"
    segment = json.loads(segment_path.read_text()) if segment_path.exists() else None
    if segment is not None:
        assert segment["result_sha256"] == hashlib.sha256(result_bytes).hexdigest(), "Stale segment verification."
    args.output_dir.mkdir(parents=True)
    cameras = FIXED_CAMERAS
    with (
        h5py.File(args.capture_dir / "vla_raw.h5", "r") as raw,
        np.load(args.capture_dir / "scene.npz", allow_pickle=False) as scene,
    ):
        indices = validate_alignment(raw, scene)
        steps = raw["observations/step"][:]
        end_step = args.end_step if args.end_step is not None else int(steps[-1])
        keep = np.flatnonzero((steps >= args.start_step) & (steps <= end_step))
        assert len(keep) >= 2, "Crop must contain at least one complete transition."
        indices = indices[keep]
        observation_slice = slice(int(keep[0]), int(keep[-1]) + 1)
        command_slice = slice(int(steps[keep[0]]), int(steps[keep[-1]]))
        assert 0 <= args.preview_index < len(indices)
        renderer = LibraryRenderer(scene, 640, 480)
        calibration = {}
        output = h5py.File(args.output_dir / "episode.h5", "x") if args.export else None
        try:
            if output is not None:
                for group, selection in (("observations", observation_slice), ("commands", command_slice)):

                    def copy_dataset(name, dataset):
                        if isinstance(dataset, h5py.Dataset):
                            output.create_dataset(f"{group}/{name}", data=dataset[selection])

                    raw[group].visititems(copy_dataset)
                for key, value in raw.attrs.items():
                    output.attrs[key] = value
                output.attrs.update(
                    schema="library-vla-episode-v1",
                    status="rendering",
                    instruction=args.instruction,
                    renderer="nvdiffrast synthetic RGB from measured rigid-body poses; not physical camera data",
                    physics_verified=bool(report.get("success") and report.get("verification_status") == "complete"),
                    subtask_verified=bool(segment and segment["success"]),
                    subtask_scope=segment["scope"] if segment else "unverified",
                    training_accepted=False,
                )
            for name, (eye, target, fov) in cameras.items():
                renderer.camera_eye, renderer.camera_target, renderer.fov = eye, target, fov
                renderer.set_camera()
                calibration[name] = camera_calibration(renderer)
                selected = range(len(indices)) if args.export else [args.preview_index]
                images = None
                if output is not None:
                    images = output.create_dataset(
                        f"observations/rgb/{name}",
                        shape=(len(indices), 480, 640, 3),
                        dtype="uint8",
                        chunks=(1, 480, 640, 3),
                        compression="gzip",
                        compression_opts=1,
                    )
                for index in selected:
                    rgb = renderer.render(scene["poses"][indices[index]])
                    assert rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8
                    if index == args.preview_index:
                        Image.fromarray(rgb).save(args.output_dir / f"preview_{name}.png")
                    if images is not None:
                        images[index] = rgb
            if output is not None:
                output.attrs["calibration_json"] = json.dumps(calibration)
                output.attrs["status"] = (
                    "pending_visual_review"
                    if output.attrs["physics_verified"] or output.attrs["subtask_verified"]
                    else "diagnostic_only"
                )
        finally:
            if output is not None:
                output.close()
        summary = dict(
            observations=len(indices),
            transitions=len(indices) - 1,
            instruction=args.instruction,
            first_step=int(steps[keep[0]]),
            last_step=int(steps[keep[-1]]),
            calibration=calibration,
            training_accepted=False,
            segment_verification=segment,
            source=str(args.capture_dir.resolve()),
            note="Fixed cameras never use teacher phase or true target pose. RGB is synthetic, not RTX or real footage.",
        )
        (args.output_dir / "export.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({key: summary[key] for key in ("observations", "transitions", "training_accepted")}))


if __name__ == "__main__":
    main()

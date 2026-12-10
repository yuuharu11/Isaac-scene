# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Read pilot HDF5 episodes without resampling their applied motor targets."""

import h5py
import hashlib
import json
import numpy as np
from pathlib import Path


def motor_channels(episode, group):
    """Return 29 active motor channels in recorded joint order.

    Args:
        episode: Open episode HDF5 file.
        group: Observations or commands.

    Returns:
        Samples and channel names; driving wheels use velocity, all other joints position.
    """
    command = group == "commands"
    suffix = "_target" if command else ""
    arrays, labels = [], []
    for body in ("robot", "left", "right"):
        names = json.loads(episode.attrs[body + "_joint_names"])
        velocity = episode[f"{group}/{body}/joint_vel{suffix}"][:]
        values = episode[f"{group}/{body}/joint_pos{suffix}"][:]
        driving = np.asarray([name.startswith("wheel_driving_") for name in names])
        if command:
            assert np.all(velocity[:, ~driving] == 0), "Nonzero velocity target needs a new adapter."
        values[:, driving] = velocity[:, driving]
        arrays.append(values)
        labels.extend(f"{body}/{name}/{'velocity' if drive else 'position'}" for name, drive in zip(names, driving))
    values = np.concatenate(arrays, axis=-1)
    assert values.shape[1] == 29 and np.isfinite(values).all()
    return values, labels


class LibraryPi05Dataset:
    """Pair each real 20 Hz observation with a future 240 Hz action chunk.

    Args:
        manifest_path: Preparation manifest, with explicit episode allowlist.
        horizon: Number of physics commands predicted per observation.
    """

    def __init__(self, manifest_path, horizon=48):
        assert horizon > 0, "Action horizon must be positive."
        self.manifest = json.loads(Path(manifest_path).read_text())
        self.horizon = horizon
        self.episodes, self.samples = [], []
        for entry in self.manifest["episodes"]:
            path = Path(entry["path"])
            assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], "Episode changed."
            with h5py.File(path, "r") as source:
                assert source.attrs["subtask_verified"], "Unverified segment."
                steps = source["observations/step"][:]
                commands = source["commands/step"][:]
                assert np.all(np.diff(commands) == 1) and np.all(np.diff(steps) == 12)
                assert commands[0] == steps[0] and commands[-1] + 1 == steps[-1]
                assert np.isclose(source.attrs["dt_s"], 1 / 240)
                state, labels = motor_channels(source, "observations")
                actions, action_labels = motor_channels(source, "commands")
                assert labels == action_labels == self.manifest["channels"]
                episode_index = len(self.episodes)
                self.samples.extend(
                    (episode_index, i, int(step - commands[0]))
                    for i, step in enumerate(steps)
                    if step - commands[0] + horizon <= len(commands)
                )
                self.episodes.append((path, state, actions, entry["prompt"]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        episode_index, frame, start = self.samples[index]
        path, state, actions, prompt = self.episodes[episode_index]
        with h5py.File(path, "r") as source:
            image_a = source["observations/rgb/shelf_a"][frame]
            image_b = source["observations/rgb/shelf_b"][frame]
        return {
            "state": state[frame].copy(),
            "actions": actions[start : start + self.horizon].copy(),
            "image": {
                "base_0_rgb": image_a,
                "left_wrist_0_rgb": image_b,
                "right_wrist_0_rgb": np.zeros_like(image_a),
            },
            "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_, "right_wrist_0_rgb": np.False_},
            "prompt": prompt,
        }


def prepare(source_dir, output_dir):
    """Write a derived smoke-training allowlist; preserve original acceptance flags.

    Args:
        source_dir: Verified variation package directory.
        output_dir: New preparation directory.
    """
    source_dir, output_dir = Path(source_dir).resolve(), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    source_manifest = json.loads((source_dir / "manifest.json").read_text())
    prompts = {
        "extract_contact": "Grasp the book with the white tag, lift it and pull it toward the robot.",
        "clear_then_extract": "Grasp the book with the white tag, lift it and pull it toward the robot.",
        "relocate_blocker": None,
    }
    entries, channels = [], None
    for entry in source_manifest["episodes"]:
        assert entry["subtask_success"]
        path = source_dir / "episodes" / entry["id"] / "episode.h5"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == entry["episode_sha256"]
        with h5py.File(path, "r") as source:
            _, current = motor_channels(source, "commands")
        assert channels is None or channels == current
        channels = current
        prompt = prompts[entry["scope"]]
        if prompt is None:
            adjective = "horizontal" if entry["id"] == "horizontal-book" else "tilted"
            prompt = f"Stand the {adjective} book upright and move it to the empty space on the robot's right."
        entries.append(dict(id=entry["id"], path=str(path), sha256=digest, prompt=prompt))
    manifest = dict(
        schema="library-pi05-smoke-v1",
        purpose="pipeline_smoke_only",
        training_accepted=False,
        split="all_five_for_smoke_no_heldout_claim",
        observation_hz=20,
        action_hz=240,
        action_horizon=48,
        channels=channels,
        episodes=entries,
        second_view="Fixed shelf_b camera occupies the second image slot; it is not a wrist camera.",
    )
    manifest_path = output_dir / "dataset.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    dataset = LibraryPi05Dataset(manifest_path)
    statistics = {}
    for key, offset in (("state", 1), ("actions", 2)):
        values = np.concatenate([episode[offset] for episode in dataset.episodes]).astype(np.float64)
        statistics[key] = dict(
            mean=values.mean(0).tolist(),
            std=values.std(0).tolist(),
            q01=np.quantile(values, 0.01, axis=0).tolist(),
            q99=np.quantile(values, 0.99, axis=0).tolist(),
        )
    (output_dir / "norm_stats.json").write_text(json.dumps(dict(norm_stats=statistics), indent=2) + "\n")
    (output_dir / "validation.json").write_text(
        json.dumps(
            dict(samples=len(dataset), episodes=len(entries), action_shape=[48, 29], physics_replay_verified=False),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir")
    parser.add_argument("output_dir")
    args = parser.parse_args()
    prepare(args.source_dir, args.output_dir)

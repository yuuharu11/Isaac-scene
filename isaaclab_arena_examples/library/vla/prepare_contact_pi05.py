# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Prepare contact-only pilot clips without relabeling their classical approach or retreat."""

import argparse
import h5py
import hashlib
import json
import numpy as np
from pathlib import Path

from isaaclab_arena_examples.library.vla.pi05_dataset import LibraryPi05Dataset, motor_channels


def clip_bounds(source, first, last):
    """Return complete observation/command slices contained in the named contact phases."""
    phases = source["commands/phase"][:].astype(str)
    commands, steps = source["commands/step"][:], source["observations/step"][:]
    begin = commands[np.flatnonzero(phases == first)[0]]
    end = commands[np.flatnonzero(phases == last)[-1]] + 1
    keep = np.flatnonzero((steps >= begin) & (steps <= end))
    assert len(keep) >= 5, "Contact clip must contain at least 48 future physics commands."
    obs_slice = slice(int(keep[0]), int(keep[-1]) + 1)
    cmd_slice = slice(int(np.searchsorted(commands, steps[keep[0]])), int(np.searchsorted(commands, steps[keep[-1]])))
    return obs_slice, cmd_slice


def prepare(grasp_paths, return_path, output, delta_joints=False):
    """Create pilot-only grasp/return clips and their local training manifest.

    Args:
        grasp_paths: Verified RGB episodes containing grip_loan.
        return_path: One or more verified RGB return episodes through release_return.
        output: Fresh derived dataset directory.
        delta_joints: Learn robot position increments relative to the observed state.
    """
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "episodes").mkdir()
    episodes, channels = [], None
    inputs = [(f"grasp-{i}", Path(path), "grasp", "grip_loan", "grip_loan") for i, path in enumerate(grasp_paths)]
    return_paths = [return_path] if isinstance(return_path, (str, Path)) else return_path
    inputs.extend(
        (f"return-{i}", Path(path), "return", "return_insert", "release_return") for i, path in enumerate(return_paths)
    )
    for name, path, role, first, last in inputs:
        path = path.resolve()
        destination = output / "episodes" / f"{name}.h5"
        with h5py.File(path, "r") as source, h5py.File(destination, "x") as target:
            assert source.attrs["subtask_verified"] and not source.attrs["training_accepted"]
            obs_slice, cmd_slice = clip_bounds(source, first, last)
            for group, selection in (("observations", obs_slice), ("commands", cmd_slice)):

                def copy(name, dataset):
                    if isinstance(dataset, h5py.Dataset):
                        target.create_dataset(f"{group}/{name}", data=dataset[selection], compression="gzip")

                source[group].visititems(copy)
            for key, value in source.attrs.items():
                target.attrs[key] = value
            prompt = (
                "Grasp the book with the white tag."
                if role == "grasp"
                else "Insert the held book into the empty shelf space, seat it, and release it."
            )
            target.attrs.update(
                instruction=prompt,
                training_accepted=False,
                contact_role=role,
                parent_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            _, labels = motor_channels(target, "commands")
            assert channels is None or labels == channels
            channels = labels
        episodes.append(
            dict(
                id=name,
                path=str(destination),
                sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                prompt=prompt,
                role=role,
                parent_path=str(path),
            )
        )
    mask = [delta_joints and name.startswith("robot/") and name.endswith("/position") for name in channels]
    manifest = dict(
        action_spec=dict(joint_delta_mask=mask if delta_joints else None),
        schema="library-pi05-contact-v1",
        purpose="contact_only_pilot",
        training_accepted=False,
        split="all_for_pipeline_no_heldout_claim",
        channels=channels,
        episodes=episodes,
        observation_hz=20,
        action_hz=240,
        action_horizon=48,
    )
    manifest_path = output / "dataset.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    dataset = LibraryPi05Dataset(manifest_path)
    stats = {}
    for key, index in (("state", 1), ("actions", 2)):
        if key == "actions" and delta_joints:
            chunks = []
            for episode_index, frame, start in dataset.samples:
                episode = dataset.episodes[episode_index]
                actions = episode[2][start : start + 48].copy()
                actions[:, mask] -= episode[1][frame, mask]
                chunks.append(actions)
            values = np.concatenate(chunks).astype(np.float64)
        else:
            values = np.concatenate([episode[index] for episode in dataset.episodes]).astype(np.float64)
        stats[key] = dict(
            mean=values.mean(0).tolist(),
            std=values.std(0).tolist(),
            q01=np.quantile(values, 0.01, axis=0).tolist(),
            q99=np.quantile(values, 0.99, axis=0).tolist(),
        )
    (output / "norm_stats.json").write_text(json.dumps(dict(norm_stats=stats), indent=2) + "\n")
    (output / "validation.json").write_text(
        json.dumps(dict(episodes=len(episodes), samples=len(dataset), physics_replay_verified=False), indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grasp", nargs="+", required=True)
    parser.add_argument("--return-episode", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--delta-joints", action="store_true")
    args = parser.parse_args()
    prepare(args.grasp, args.return_episode, args.output, args.delta_joints)

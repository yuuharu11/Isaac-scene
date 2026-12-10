# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Stream measured observations and actual per-step motor targets for offline RGB pairing."""

import h5py
import hashlib
import json
import numpy as np
from pathlib import Path


class LibraryVLARecorder:
    """Record raw transitions without declaring them accepted training demonstrations."""

    def __init__(self, directory, robot, tools, dt, stride, metadata):
        """Open a new append-only HDF5 episode.

        Args:
            directory: Fresh run output directory.
            robot: Initialized S1 articulation.
            tools: Side-keyed tool dictionaries.
            dt: Physics interval in seconds.
            stride: Number of physics intervals per observation.
            metadata: Scene/scenario provenance copied into the recording.
        """
        self.robot, self.tools = robot, tools
        self.dt, self.stride = dt, stride
        self.file = h5py.File(Path(directory) / "vla_raw.h5", "x")
        self.file.attrs.update(
            schema="library-vla-raw-v1",
            dt_s=dt,
            observation_stride=stride,
            status="recording",
            metadata_json=json.dumps(metadata),
            action_semantics="Motor targets applied over [step*dt, (step+1)*dt); all joints in recorded name order",
            quaternion_convention="xyzw",
        )
        manifest = Path(directory) / "source_manifest.json"
        if manifest.exists():
            self.file.attrs["source_manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
        for name, body in self.bodies.items():
            self.file.attrs[name + "_joint_names"] = json.dumps(list(body.joint_names))
            self.file.attrs[name + "_joint_position_units"] = json.dumps(
                ["m" if name != "robot" or joint == "torso_lift_joint1" else "rad" for joint in body.joint_names]
            )
        self.last_action = -1
        self.last_observation = -1

    @property
    def bodies(self):
        """Return articulations in a stable robot, left, right order."""
        return dict(robot=self.robot, **{side: self.tools[side]["tool"] for side in ("left", "right")})

    @staticmethod
    def array(value):
        """Copy a proxy tensor without retaining a live simulation buffer.

        Args:
            value: Isaac Lab proxy array.

        Returns:
            Finite one-environment numpy array.
        """
        result = value.torch[0].detach().cpu().numpy().copy()
        assert np.isfinite(result).all(), "Nonfinite state or command."
        return result

    def append(self, key, value):
        """Append one scalar or vector to a resizable dataset.

        Args:
            key: HDF5 dataset path.
            value: One scalar or vector sample.
        """
        value = np.asarray(value)
        if key not in self.file:
            self.file.create_dataset(key, shape=(0, *value.shape), maxshape=(None, *value.shape), dtype=value.dtype)
        dataset = self.file[key]
        assert dataset.shape[1:] == value.shape, "Dataset sample shape changed."
        dataset.resize(len(dataset) + 1, axis=0)
        dataset[-1] = value

    def observe(self, step):
        """Record the measured state at a boundary before its next action.

        Args:
            step: Number of completed physics steps.
        """
        assert step > self.last_observation and step <= self.last_action + 1
        self.append("observations/step", np.int64(step))
        for name, body in self.bodies.items():
            for field in ("joint_pos", "joint_vel", "root_link_pose_w"):
                self.append(f"observations/{name}/{field}", self.array(getattr(body.data, field)))
        self.last_observation = step

    def command(self, step, phase):
        """Copy targets after controller writes and immediately before stepping physics.

        Args:
            step: Beginning boundary of the next physics interval.
            phase: Diagnostic teacher phase, excluded from policy observations.
        """
        assert step == self.last_action + 1
        self.append("commands/step", np.int64(step))
        assert len(phase.encode("utf-8")) <= 96
        self.append("commands/phase", np.asarray(phase.encode("utf-8"), dtype="S96"))
        for name, body in self.bodies.items():
            for field in ("joint_pos_target", "joint_vel_target"):
                self.append(f"commands/{name}/{field}", self.array(getattr(body.data, field)))
        self.last_action = step

    def close(self, error=None):
        """Close a raw artifact which still requires images and independent task acceptance.

        Args:
            error: Captured runtime error, if any.
        """
        self.file.attrs["status"] = "failed" if error else "pending_images_and_verification"
        self.file.attrs["error"] = error or ""
        self.file.flush()
        self.file.close()

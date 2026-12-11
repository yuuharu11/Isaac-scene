# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Forward and inverse kinematics of the Manmaru YOR lift and reBot arms from the patched URDF, without Isaac Sim."""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from isaaclab_arena_examples.library.robots.manmaru_yor_robot import HOME_ARM_POSE, LIFT_JOINTS, PATCHED_URDF

TCP_OFFSET = (0.0, 0.0, 0.15539)
"""Tool centre point in the link6 frame (the official end_link origin, between the fingertips)."""


def _origin(element):
    matrix = np.eye(4)
    if element is not None:
        matrix[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in element.get("rpy", "0 0 0").split()]).as_matrix()
        matrix[:3, 3] = [float(v) for v in element.get("xyz", "0 0 0").split()]
    return matrix


class ManmaruKinematics:
    """Chain kinematics in the base_footprint frame; joint values are given by name."""

    def __init__(self, urdf=PATCHED_URDF):
        root = ET.parse(urdf).getroot()
        self.parent = {joint.find("child").get("link"): joint for joint in root.findall("joint")}
        self.joints = {joint.get("name"): joint for joint in root.findall("joint")}
        assert LIFT_JOINTS[0] in {joint.get("name") for joint in root.findall("joint")}, f"Unpatched URDF: {urdf}"
        self.limits = {
            joint.get("name"): (float(limit.get("lower")), float(limit.get("upper")))
            for joint in root.findall("joint")
            if (limit := joint.find("limit")) is not None and joint.get("type") in ("revolute", "prismatic")
        }

    def link_pose(self, link, q):
        """Return the 4x4 pose of a URDF link for joint values q (missing joints are zero)."""
        chain = []
        while link in self.parent:
            chain.append(self.parent[link])
            link = self.parent[link].find("parent").get("link")
        pose = np.eye(4)
        for joint in reversed(chain):
            pose = pose @ _origin(joint.find("origin"))
            value = q.get(joint.get("name"), 0.0)
            if joint.get("type") in ("fixed", "floating") or value == 0.0:
                continue
            axis = np.array([float(v) for v in joint.find("axis").get("xyz").split()])
            motion = np.eye(4)
            if joint.get("type") == "prismatic":
                motion[:3, 3] = axis * value
            else:
                motion[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
            pose = pose @ motion
        return pose

    def joint_axis(self, name, q):
        """Return a joint's axis direction in the base_footprint frame."""
        joint = self.joints[name]
        pose = self.link_pose(joint.find("child").get("link"), q)
        return pose[:3, :3] @ np.array([float(v) for v in joint.find("axis").get("xyz").split()])

    def tcp_pose(self, side, q):
        """Return the tool centre point pose; its Z axis is the approach and its Y axis the jaw stroke."""
        pose = self.link_pose(f"{side}_link6", q).copy()
        pose[:3, 3] = pose[:3, :3] @ TCP_OFFSET + pose[:3, 3]
        return pose

    def solve(self, side, position, lift, approach=(1.0, 0.0, 0.0), seed=None, restarts=24):
        """Solve one arm for a TCP position with the given approach direction and a horizontal jaw stroke.

        Args:
            side: "left" or "right".
            position: TCP target in the base_footprint frame.
            lift: Fixed lift joint value.
            approach: Desired tool Z axis in the base_footprint frame.
            seed: Optional starting joint values (six arm joints); defaults to the home pose.
            restarts: Random restarts tried when the seed does not converge.

        Returns:
            Six joint values and the position error in metres.
        """
        names = [f"{side}_joint{i}" for i in range(1, 7)]
        lower, upper = (np.array([self.limits[n][k] for n in names]) for k in (0, 1))
        home = np.array([HOME_ARM_POSE[n] for n in names])
        approach = np.asarray(approach, float) / np.linalg.norm(approach)
        position = np.asarray(position, float)

        def residual(x):
            pose = self.tcp_pose(side, {LIFT_JOINTS[0]: lift, **dict(zip(names, x))})
            # Position dominates; orientation and a weak pull to home pick among redundant solutions.
            return np.r_[(pose[:3, 3] - position) * 10.0, pose[:3, 2] - approach, pose[2, 1], 0.02 * (x - home)]

        start = np.clip(home if seed is None else np.asarray(seed, float), lower, upper)
        best = least_squares(residual, start, bounds=(lower, upper))
        rng = np.random.default_rng(0)
        for _ in range(restarts):
            if best.cost < 1e-4:
                break
            trial = least_squares(residual, rng.uniform(lower, upper), bounds=(lower, upper))
            best = trial if trial.cost < best.cost else best
        pose = self.tcp_pose(side, {LIFT_JOINTS[0]: lift, **dict(zip(names, best.x))})
        return best.x, float(np.linalg.norm(pose[:3, 3] - position))

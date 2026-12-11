# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Manmaru YOR two-arm shelving: take a book from the trolley, widen a gap on the shelf, and slide the book in.

The right reBot gripper picks the book from the book trolley beside bookcase A and tucks it close to the body.
The left gripper, closed into a narrow paddle, enters a gap that is too narrow for the held book and slides the
loose neighbouring books aside. The right arm then slides the book into the widened gap. Grippers hold by
friction only. The base is a floating, gravity-free articulation that hovers 3 mm above the floor and follows a
holonomic path through root velocity commands (the swerve modules are steered and spun to match but do not carry
load). The base only travels with both arms folded; once it stands in front of the trolley or the shelf, the
working arm reaches straight forward along a Cartesian path solved by continuation, and draws back before the base
moves again.
"""

import argparse
import json
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path

from isaaclab_arena_examples.library.reference.manmaru_yor_library_scene import (
    FLOOR_Z,
    GAP_LOW,
    GAP_WIDTH,
    LEVELS,
    NEIGHBOUR_HEIGHTS,
    PUSH,
    SHELVE_SLOT,
    TROLLEY_BOOK,
)
from isaaclab_arena_examples.library.robots.galbot_robot import smooth_fraction
from isaaclab_arena_examples.library.robots.manmaru_yor_robot import (
    FINGER_JOINTS,
    LEFT_ARM_JOINTS,
    LIFT_JOINTS,
    RIGHT_ARM_JOINTS,
    STEERING_JOINTS,
    WHEEL_JOINTS,
    WHEEL_RADIUS,
)

BOOKS = ("trolley_book", *(f"neighbour{i}" for i in range(len(NEIGHBOUR_HEIGHTS))))
"""Dynamic books: the one to shelve and the loose neighbours the helper arm pushes."""
ARM_JOINTS = {"left": LEFT_ARM_JOINTS, "right": RIGHT_ARM_JOINTS}
SIDE_SIGN = {"right": 1.0, "left": -1.0}
HOVER = 0.003
"""Wheel clearance above the floor; the base is driven by root velocity, not wheel contact."""
GRIP_DEPTH = 0.025
"""Book centre ahead of the tool centre (fingertips); the gripper housing stays 2 cm off neighbouring spines."""
GRIP_ABOVE_CENTRE = 0.02
"""Tool centre above the book centre when grasping."""
OPEN, SQUEEZE = 0.03, 0.0
"""Finger joint magnitudes: open between neighbours, and closed 7 mm inside the 35 mm book."""
WORK_REACH = (0.475, -0.21, 0.20)
"""Right tool centre in the work pose, relative to the base (X, Y) and the mounting plate (Z); the left mirrors Y."""
CARRY_TCP_Z = 1.16
"""Tool height while carrying: the book bottom clears the other trolley books."""
TUCK = (0.25, -0.26, 0.25)
"""Right tool centre while the helper works: the held book stays 5 cm in front of the bookcase."""
PUSH_TCP = (1.325, 0.08)
"""Helper tool centre X and height above the shelf board while pushing the loose books."""
FINGER_FORCE = 20.0
"""Finger force limit in newtons (the URDF lists 8 N); with rubber pads this holds the cantilevered book."""
PAD_FRICTION = 1.5
"""Static and dynamic friction of the finger pads (averaged with the book's 0.5)."""
REACH = 0.22
"""Distance the tool centre travels straight forward from the drawn-back pose to the work pose."""
STOW = {"left": (0.22, 0.24, 0.02), "right": (0.22, -0.24, 0.02)}
"""Tool centre relative to the mounting plate while travelling."""


@dataclass
class Segment:
    """One timed motion: base and lift interpolate, arm joints follow sampled paths."""

    phase: str
    duration: float
    base: tuple
    lift: float
    arms: dict = field(default_factory=dict)
    fingers: dict = field(default_factory=dict)
    settle: float = 0.0


def plate_offset(ik):
    """Return the mounting plate height above base_footprint at zero lift."""
    return float(ik.link_pose("mounting_plate", {})[2, 3])


def plan(ik):
    """Return the timed segments of the two-arm shelving task.

    Args:
        ik: ManmaruKinematics instance.

    Returns:
        Segments and the initial joint targets by name.
    """
    z0 = FLOOR_Z + HOVER
    plate0 = plate_offset(ik)
    state = {"base": (0.0, -0.25), "lift": 0.10, "q": {}, "tcp": dict(STOW)}

    def stow_q(side, lift):
        goal = np.array(STOW[side]) + [0, 0, plate0 + lift]
        q, error = ik.solve(side, goal, lift)
        assert error < 0.003, f"Stow unreachable: {side} {error:.4f}"
        return q

    def lift_for(tcp_z):
        lift = tcp_z - z0 - plate0 - WORK_REACH[2]
        assert 0.0 <= lift <= 0.6, f"Tool height {tcp_z:.3f} m needs lift {lift:.3f}"
        return lift

    def base_for(book, side):
        """Base position that puts the work-pose jaws of one arm GRIP_DEPTH behind a book centre."""
        return (book[0] - GRIP_DEPTH - WORK_REACH[0], book[1] - SIDE_SIGN[side] * WORK_REACH[1])

    def work_tcp(side):
        return (WORK_REACH[0], SIDE_SIGN[side] * WORK_REACH[1], WORK_REACH[2])

    for side in ARM_JOINTS:
        state["q"][side] = stow_q(side, state["lift"])
    initial = {LIFT_JOINTS[0]: state["lift"]}
    for side, names in ARM_JOINTS.items():
        initial.update(dict(zip(names, map(float, state["q"][side]))))
    # Home-seeded elbow-up solutions; the poses are fixed relative to the plate, so they hold at any lift.
    q_work = {}
    for side in ARM_JOINTS:
        goal = np.array(work_tcp(side)) + [0, 0, plate0]
        q_work[side], error = ik.solve(side, goal, 0.0, restarts=0)
        assert error < 0.002, f"{side} work pose unreachable ({error:.4f} m)"
    segments = []

    def move(phase, duration, base=None, lift=None, fingers=None, settle=0.0):
        """Append a base, lift and finger motion with the arms held."""
        base = state["base"] if base is None else base
        lift = state["lift"] if lift is None else lift
        segments.append(Segment(phase, duration, tuple(base), lift, {}, fingers or {}, settle))
        state["base"], state["lift"] = tuple(base), lift

    def joint_move(phase, duration, side, q, tcp, lift=None, fingers=None):
        """Append a joint-space move of one arm, optionally with lift and finger changes."""
        lift = state["lift"] if lift is None else lift
        path = np.linspace(state["q"][side], q, 25)
        segments.append(Segment(phase, duration, state["base"], lift, {side: path}, fingers or {}))
        state["q"][side], state["tcp"][side], state["lift"] = q, tuple(tcp), lift

    def ik_point(side, tcp):
        """Joint target for a tool centre relative to the plate, continued from the work pose.

        Continuation keeps the elbow-up branch and the wrist roll of the work pose, so the jaws stay level.
        """
        start, goal = np.array(work_tcp(side)), np.array(tcp)
        q = q_work[side]
        for s in np.linspace(0.0, 1.0, 25)[1:]:
            q_next, error = ik.solve(side, start + (goal - start) * s + [0, 0, plate0], 0.0, seed=q, restarts=0)
            assert error < 0.002, f"{side} tool centre {tcp} unreachable ({error:.4f} m)"
            assert np.abs(q_next - q).max() < 0.25, f"{side}: IK branch jump towards {tcp}"
            q = q_next
        return q

    def cart_move(phase, duration, side, goal, settle=0.0):
        """Append a straight tool-centre path of one arm (relative to the plate), solved by continuation."""
        start, goal = np.array(state["tcp"][side]), np.array(goal)
        path = [state["q"][side]]
        for s in np.linspace(0.0, 1.0, 25)[1:]:
            point = start + (goal - start) * s
            q, error = ik.solve(side, point + [0, 0, plate0], 0.0, seed=path[-1], restarts=0)
            assert error < 0.002, f"{phase}: path point unreachable ({error:.4f} m)"
            assert np.abs(q - path[-1]).max() < 0.25, f"{phase}: IK branch jump"
            path.append(q)
        segments.append(Segment(phase, duration, state["base"], state["lift"], {side: np.array(path)}, {}, settle))
        state["q"][side], state["tcp"][side] = path[-1], tuple(goal)

    def stow(phase, side, fingers=None):
        lift = state["lift"] + 0.04
        joint_move(phase, 2.5, side, stow_q(side, lift), STOW[side], lift=lift, fingers=fingers)

    def reach_tcp(side, y=0.0):
        """Tool centre with the arm drawn back REACH from the work pose, at the same height."""
        x, wy, z = work_tcp(side)
        return (x - REACH, wy + y, z)

    # The base only travels with both arms folded (the held book tucked in); the lift and the arms move only
    # while the base stands still in front of the target, and each arm reaches straight forward from there.
    move("start", 1.5, fingers={"left": OPEN, "right": OPEN})
    # Right arm takes the book from the trolley and tucks it in.
    pick = base_for(TROLLEY_BOOK, "right")
    move("pick/drive_to_trolley", 4.5, base=pick, settle=0.3)
    move("pick/set_height", 2.0, lift=lift_for(TROLLEY_BOOK[2] + GRIP_ABOVE_CENTRE))
    joint_move("pick/ready_arm", 2.5, "right", ik_point("right", reach_tcp("right")), reach_tcp("right"))
    cart_move("pick/reach", 2.5, "right", work_tcp("right"), settle=0.5)
    move("pick/grip", 1.5, fingers={"right": SQUEEZE}, settle=0.5)
    move("pick/lift_book", 2.0, lift=lift_for(CARRY_TCP_Z))
    cart_move("pick/retract", 2.0, "right", reach_tcp("right"))
    cart_move("pick/tuck_book", 2.0, "right", TUCK)
    move("pick/lower_lift", 2.0, lift=lift_for(LEVELS[2] + PUSH_TCP[1]))
    # Left arm closes into a paddle, enters the narrow gap and slides the loose books aside.
    gap = (PUSH_TCP[0] - WORK_REACH[0], GAP_LOW + GAP_WIDTH / 2 - SIDE_SIGN["left"] * WORK_REACH[1])
    move("gap/drive_to_gap", 3.5, base=(0.30, gap[1]))
    move("gap/approach_shelf", 3.5, base=gap, settle=0.3)
    joint_move(
        "gap/ready_arm", 2.5, "left", ik_point("left", reach_tcp("left")), reach_tcp("left"), fingers={"left": SQUEEZE}
    )
    cart_move("gap/insert_paddle", 3.0, "left", work_tcp("left"), settle=0.5)
    wx, wy, wz = work_tcp("left")
    cart_move("gap/push_books", 3.5, "left", (wx, wy + PUSH, wz), settle=0.5)
    cart_move("gap/withdraw", 2.5, "left", reach_tcp("left", PUSH))
    stow("gap/stow_arm", "left", fingers={"left": OPEN})
    # Right arm slides the book into the widened gap.
    slot = base_for(SHELVE_SLOT, "right")
    move("shelve/drive_to_slot", 3.5, base=slot, settle=0.3)
    cart_move("shelve/untuck_book", 2.5, "right", reach_tcp("right"))
    # Book bottom 8 mm above the shelf board before sliding in.
    move("shelve/set_height", 2.0, lift=lift_for(SHELVE_SLOT[2] + GRIP_ABOVE_CENTRE + 0.008))
    cart_move("shelve/insert_book", 4.5, "right", work_tcp("right"), settle=0.5)
    move("shelve/release", 1.5, fingers={"right": OPEN}, settle=0.5)
    cart_move("shelve/withdraw", 2.5, "right", reach_tcp("right"))
    stow("shelve/stow_arm", "right")
    move("leave", 3.0, base=(state["base"][0] - 0.30, state["base"][1]))
    move("done", 2.0)
    return segments, initial


def parse_args():
    """Parse arguments before launching Isaac Sim."""
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stop-after", help="Debug: end after the named phase (the run is then unverified).")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.device != "cpu":
        parser.error("Use --device cpu.")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Choose a fresh output directory.")
    if args.visualizer is None:
        args.visualizer = [] if args.headless else ["kit"]
    return args


class SwerveAnimator:
    """Steer and spin each module to roll along the commanded base velocity (visual; wheels do not touch)."""

    def __init__(self, ik):
        self.ik = ik
        self.angles = np.linspace(-np.pi, np.pi, 721)
        self.axles = {}
        for steer, wheel in zip(STEERING_JOINTS, WHEEL_JOINTS):
            self.axles[steer] = np.array([ik.joint_axis(wheel, {steer: a}) for a in self.angles])
        self.steer = {name: 0.0 for name in STEERING_JOINTS}

    def command(self, velocity):
        """Return steering angles and wheel speeds for a planar base velocity."""
        speed = float(np.linalg.norm(velocity))
        spins = {}
        for steer, wheel in zip(STEERING_JOINTS, WHEEL_JOINTS):
            axles = self.axles[steer]
            if speed > 0.01:
                direction = np.array([*velocity, 0.0]) / speed
                misalignment = np.abs(axles @ direction)
                # Prefer the nearest of the two equivalent module angles.
                cost = misalignment + 0.05 * np.abs(np.angle(np.exp(1j * (self.angles - self.steer[steer]))))
                self.steer[steer] = float(self.angles[int(np.argmin(cost))])
            index = int(np.argmin(np.abs(self.angles - self.steer[steer])))
            rolling = np.cross(axles[index], [0, 0, 1.0])
            spins[wheel] = float(np.array([*velocity, 0.0]) @ rolling) / WHEEL_RADIUS
        return dict(self.steer), spins


def run(args, app):
    """Execute the library round and record measured poses."""
    import torch
    from scipy.spatial.transform import Rotation

    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation

    from isaaclab_arena_examples.library.common.crowded_capture import GenericCapture
    from isaaclab_arena_examples.library.reference.manmaru_yor_library_scene import create_manmaru_library
    from isaaclab_arena_examples.library.robots.manmaru_yor_kinematics import ManmaruKinematics
    from isaaclab_arena_examples.library.robots.manmaru_yor_robot import capture_colors, make_manmaru_yor_cfg

    ik = ManmaruKinematics()
    segments, initial = plan(ik)
    animator = SwerveAnimator(ik)
    dt = 1 / 240
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt, device="cpu", use_fabric=False))
    books, metadata = create_manmaru_library(sim)
    z0 = FLOOR_Z + HOVER
    cfg = make_manmaru_yor_cfg(position=(*segments[0].base, z0))
    cfg.spawn.articulation_props.fix_root_link = False
    cfg.spawn.activate_contact_sensors = False
    cfg.init_state.joint_pos = {
        **initial,
        **{n: s * OPEN for side in ARM_JOINTS for n, s in zip(FINGER_JOINTS[side], (1, -1))},
    }
    cfg.actuators["fingers"].effort_limit_sim = FINGER_FORCE
    robot = Articulation(cfg)
    pad = sim_utils.RigidBodyMaterialCfg(static_friction=PAD_FRICTION, dynamic_friction=PAD_FRICTION)
    pad.func("/World/Materials/GripperPad", pad)
    from pxr import Usd, UsdPhysics, UsdShade

    # Colliders may be instance proxies, so bind on the finger bodies and let them inherit.
    material = UsdShade.Material(sim.stage.GetPrimAtPath("/World/Materials/GripperPad"))
    pads = [
        prim
        for prim in Usd.PrimRange(sim.stage.GetPrimAtPath(cfg.prim_path))
        if prim.GetName().endswith(("_finger_left_link", "_finger_right_link")) and prim.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    assert len(pads) == 4, f"Expected four finger bodies, found {[str(p.GetPath()) for p in pads]}"
    for prim in pads:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.strongerThanDescendants, "physics")
    sim.reset()
    index = {name: i for i, name in enumerate(robot.joint_names)}
    q = robot.data.default_joint_pos.torch.clone()
    robot.write_joint_position_to_sim_index(position=q)
    robot.set_joint_position_target_index(target=q)
    sim.forward()
    robot.update(dt)
    capture = GenericCapture(sim, robot, books, args.output_dir, 30, color_reader=capture_colors)
    report = {
        "success": False,
        "task": "two-arm shelving: right arm takes the trolley book, left arm widens the gap, right arm shelves",
        "scene": metadata,
        "robot": "Manmaru YOR (YOR + 2x reBot B601-DM)",
        "limitations": [
            f"finger force {FINGER_FORCE} N (URDF 8 N) and pad friction {PAD_FRICTION}",
            "base hovers 3 mm and follows root velocity commands; wheels are animated, not loaded",
            "robot gravity disabled",
            "self collisions disabled",
            "lift joint added to the official fixed mast model",
        ],
        "phases": {},
    }
    step, max_base_error = 0, 0.0
    book_track = {name: [] for name in BOOKS}
    targets = q.clone()
    fingers = {side: OPEN for side in ARM_JOINTS}

    def book_position(name):
        return books[name].data.root_link_pose_w.torch[0].numpy()

    try:
        with torch.inference_mode():
            for number, segment in enumerate(segments):
                start_base = np.asarray(segments[max(0, number - 1)].base, dtype=float)
                start_lift = float(targets[0, index[LIFT_JOINTS[0]]])
                start_fingers = dict(fingers)
                total = round((segment.duration + segment.settle) / dt)
                for local in range(total):
                    assert app.is_running(), "Simulation closed."
                    s = smooth_fraction(min(1.0, (local + 1) * dt / segment.duration))
                    # Base reference and feed-forward velocity along the quintic profile.
                    s_next = smooth_fraction(min(1.0, (local + 2) * dt / segment.duration))
                    reference = start_base + (np.asarray(segment.base) - start_base) * s
                    feed = (np.asarray(segment.base) - start_base) * (s_next - s) / dt
                    pose = robot.data.root_link_pose_w.torch[0].numpy()
                    error = np.r_[reference - pose[:2], z0 - pose[2]]
                    max_base_error = max(max_base_error, float(np.linalg.norm(error[:2])))
                    tilt = Rotation.from_quat(pose[3:7]).as_rotvec()
                    linear = np.r_[feed + 4.0 * error[:2], 4.0 * error[2]]
                    robot.write_root_link_velocity_to_sim_index(
                        root_velocity=torch.tensor([[*linear, *(-4.0 * tilt)]], dtype=torch.float32)
                    )
                    targets[0, index[LIFT_JOINTS[0]]] = start_lift + (segment.lift - start_lift) * s
                    for side, path in segment.arms.items():
                        position = s * (len(path) - 1)
                        k = min(int(position), len(path) - 2)
                        joint = path[k] + (path[k + 1] - path[k]) * (position - k)
                        for name, value in zip(ARM_JOINTS[side], joint):
                            targets[0, index[name]] = float(value)
                    for side, goal in segment.fingers.items():
                        fingers[side] = start_fingers[side] + (goal - start_fingers[side]) * s
                        for name, sign in zip(FINGER_JOINTS[side], (1, -1)):
                            targets[0, index[name]] = sign * fingers[side]
                    steer, spin = animator.command(feed)
                    for name, value in steer.items():
                        targets[0, index[name]] = value
                    velocity_targets = torch.zeros_like(targets)
                    for name, value in spin.items():
                        velocity_targets[0, index[name]] = value
                    robot.set_joint_position_target_index(target=targets)
                    robot.set_joint_velocity_target_index(target=velocity_targets)
                    robot.write_data_to_sim()
                    sim.step(render=False)
                    robot.update(dt)
                    for item in books.values():
                        item.update(dt)
                    step += 1
                    capture.record(step, segment.phase)
                    if step % 24 == 0:
                        for name in BOOKS:
                            book_track[name].append([step * dt, *book_position(name)[:3].tolist()])
                arm_tracking = {
                    side: float(
                        (
                            robot.data.joint_pos.torch[0, [index[n] for n in names]]
                            - targets[0, [index[n] for n in names]]
                        )
                        .abs()
                        .max()
                    )
                    for side, names in ARM_JOINTS.items()
                }
                finger_q = {
                    side: [round(float(robot.data.joint_pos.torch[0, index[n]]), 4) for n in FINGER_JOINTS[side]]
                    for side in ARM_JOINTS
                }
                report["phases"][segment.phase] = {
                    "end_time": step * dt,
                    "base_goal": list(segment.base),
                    "lift": segment.lift,
                    "base": robot.data.root_link_pose_w.torch[0, :3].tolist(),
                    "books": {name: book_position(name).tolist() for name in BOOKS},
                    "arm_tracking_rad": arm_tracking,
                    "finger_q": finger_q,
                }
                summary = " ".join(f"{name}={np.round(book_position(name)[:3], 3).tolist()}" for name in BOOKS)
                print(
                    f"[manmaru] {segment.phase}: t={step * dt:.1f}s {summary} "
                    f"arm_err={ {k: round(v, 3) for k, v in arm_tracking.items()} } fingers={finger_q}",
                    flush=True,
                )
                if segment.phase == args.stop_after:
                    break
        assert args.stop_after is None, f"Stopped after {args.stop_after} for debugging."
        final = {name: book_position(name) for name in BOOKS}
        upright = {name: float(Rotation.from_quat(pose[3:7]).apply([0, 0, 1])[2]) for name, pose in final.items()}
        lifted = {name: float(np.array(track)[:, 3].max() - track[0][3]) for name, track in book_track.items()}
        shelved = final["trolley_book"]
        neighbours = [name for name in BOOKS if name != "trolley_book"]
        first = book_track[neighbours[0]]
        checks = {
            "book_in_widened_gap": bool(
                abs(shelved[0] - SHELVE_SLOT[0]) < 0.03
                and abs(shelved[1] - SHELVE_SLOT[1]) < 0.015
                and abs(shelved[2] - SHELVE_SLOT[2]) < 0.01
            ),
            "book_upright": bool(upright["trolley_book"] > np.cos(np.radians(10))),
            "gap_widened_over_25mm": bool(first[-1][2] - first[0][2] > 0.025),
            "neighbours_upright_on_shelf": all(
                upright[name] > np.cos(np.radians(15)) and abs(final[name][2] - book_track[name][0][3]) < 0.01
                for name in neighbours
            ),
            "book_lifted_over_10cm": bool(lifted["trolley_book"] > 0.10),
            "base_tracking_under_5cm": max_base_error < 0.05,
        }
        report.update(
            success=all(checks.values()),
            checks=checks,
            final_book_poses={name: pose.tolist() for name, pose in final.items()},
            book_up_axis_z=upright,
            book_lift_m=lifted,
            max_base_error_m=max_base_error,
        )
    finally:
        report.update(steps=step, book_track=book_track)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        capture.record(step, "done", force=True)
        capture.save(report)
    print(json.dumps({"success": report["success"], "checks": report.get("checks")}), flush=True)
    assert report["success"], report.get("checks")


def main():
    """Run a Manmaru YOR library task in Isaac Sim."""
    args = parse_args()
    from isaaclab_arena_examples.library.common.simulation_app import SimulationAppContext

    with SimulationAppContext(args) as app:
        run(args, app)


if __name__ == "__main__":
    main()

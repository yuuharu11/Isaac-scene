# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Manmaru YOR library round: shelve a returned book with the right arm, then fetch a book with the left.

Each reBot gripper holds its book by friction only. The base is a floating, gravity-free articulation that
hovers 3 mm above the floor and follows a holonomic path through root velocity commands (the swerve modules
are steered and spun to match but do not carry load). The working arm holds one elbow-up work pose while it
handles a book: the lift sets the tool height and base motions slide the jaws in and out, so a held book
never swings through an arm reconfiguration. The idle arm stays folded.
"""

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from isaaclab_arena_examples.library.reference.manmaru_yor_library_scene import (
    BOX_HALF,
    CHECKOUT_BOOK,
    FETCH_BOOK,
    FLOOR_Z,
    RETURN_BOX_BOOK,
    SHELVE_SLOT,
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

ARM_FOR_BOOK = {"return_book": "right", "fetch_book": "left"}
"""Arm that handles each book: the right arm shelves the returned book, the left arm fetches the requested one."""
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
CARRY_TCP_Z = 1.11
"""Tool height while carrying: the book bottom clears the 0.92 m box walls."""
FINGER_FORCE = 20.0
"""Finger force limit in newtons (the URDF lists 8 N); with rubber pads this holds the cantilevered book."""
PAD_FRICTION = 1.5
"""Static and dynamic friction of the finger pads (averaged with the book's 0.5)."""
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
    """Return the timed segments of the library round (shelve with the right arm, fetch with the left).

    Args:
        ik: ManmaruKinematics instance.

    Returns:
        Segments and the initial joint targets by name.
    """
    z0 = FLOOR_Z + HOVER
    plate0 = plate_offset(ik)
    state = {"base": (0.30, -0.70), "lift": 0.10, "q": {}}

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

    for side in ARM_JOINTS:
        state["q"][side] = stow_q(side, state["lift"])
    initial = {LIFT_JOINTS[0]: state["lift"]}
    for side, names in ARM_JOINTS.items():
        initial.update(dict(zip(names, map(float, state["q"][side]))))
    # Home-seeded elbow-up solutions; the poses are fixed relative to the plate, so they hold at any lift.
    q_work = {}
    for side in ARM_JOINTS:
        goal = [WORK_REACH[0], SIDE_SIGN[side] * WORK_REACH[1], plate0 + WORK_REACH[2]]
        q_work[side], error = ik.solve(side, goal, 0.0, restarts=0)
        assert error < 0.002, f"{side} work pose unreachable ({error:.4f} m)"
    segments = []

    def move(phase, duration, base=None, lift=None, fingers=None, settle=0.0):
        """Append a base, lift and finger motion with the arms held."""
        base = state["base"] if base is None else base
        lift = state["lift"] if lift is None else lift
        segments.append(Segment(phase, duration, tuple(base), lift, {}, fingers or {}, settle))
        state["base"], state["lift"] = tuple(base), lift

    def joint_move(phase, duration, side, q, lift=None):
        """Append a joint-space move of one arm, optionally with a lift change."""
        lift = state["lift"] if lift is None else lift
        segments.append(Segment(phase, duration, state["base"], lift, {side: np.linspace(state["q"][side], q, 25)}))
        state["q"][side], state["lift"] = q, lift

    def stow(phase, side):
        lift = state["lift"] + 0.04
        joint_move(phase, 2.5, side, stow_q(side, lift), lift=lift)

    move("start", 1.5, fingers={"left": OPEN, "right": OPEN})
    # Right arm: return box -> bookcase A top row.
    pick = base_for(RETURN_BOX_BOOK, "right")
    slot = base_for(SHELVE_SLOT, "right")
    joint_move("return/ready_arm", 2.5, "right", q_work["right"], lift=lift_for(RETURN_BOX_BOOK[2] + GRIP_ABOVE_CENTRE))
    move("return/drive_to_counter", 5.0, base=(pick[0] - 0.17, pick[1]))
    move("return/insert_jaws", 2.5, base=pick, settle=0.5)
    move("return/grip", 1.5, fingers={"right": SQUEEZE}, settle=0.5)
    move("return/lift_book", 2.0, lift=lift_for(CARRY_TCP_Z))
    move("return/back_off", 1.5, base=(0.25, pick[1]))
    move("return/drive_to_shelf", 9.0, base=(0.30, slot[1]))
    # Book bottom 8 mm above the shelf board before sliding in.
    move("return/lower_to_slot", 2.0, lift=lift_for(SHELVE_SLOT[2] + GRIP_ABOVE_CENTRE + 0.008))
    move("return/insert_book", 4.5, base=slot, settle=0.5)
    move("return/release", 1.5, fingers={"right": OPEN}, settle=0.5)
    move("return/withdraw", 2.5, base=(slot[0] - 0.35, slot[1]))
    stow("return/stow_arm", "right")
    # Left arm: bookcase B top row -> checkout box.
    shelf = base_for(FETCH_BOOK, "left")
    box = base_for(CHECKOUT_BOOK, "left")
    grip_lift = lift_for(FETCH_BOOK[2] + GRIP_ABOVE_CENTRE)
    joint_move("fetch/ready_arm", 2.5, "left", q_work["left"], lift=grip_lift)
    move("fetch/drive_to_shelf", 3.0, base=(shelf[0] - 0.35, shelf[1]))
    move("fetch/insert_jaws", 3.0, base=shelf, settle=0.5)
    move("fetch/grip", 1.5, fingers={"left": SQUEEZE}, settle=0.5)
    move("fetch/lift_book", 1.0, lift=grip_lift + 0.02)
    move("fetch/pull_out", 4.0, base=(0.30, shelf[1]))
    move("fetch/raise_to_carry", 2.0, lift=lift_for(CARRY_TCP_Z))
    move("fetch/drive_to_counter", 9.0, base=(0.30, box[1]))
    move("fetch/align_with_box", 1.5, base=box)
    move("fetch/lower_into_box", 2.0, lift=lift_for(CHECKOUT_BOOK[2] + GRIP_ABOVE_CENTRE + 0.005), settle=0.5)
    move("fetch/release", 1.5, fingers={"left": OPEN}, settle=0.5)
    move("fetch/withdraw", 2.0, base=(box[0] - 0.15, box[1]))
    stow("fetch/stow_arm", "left")
    move("leave", 3.0, base=(state["base"][0] - 0.25, state["base"][1]), lift=0.15)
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
    from isaaclab_arena_examples.library.robots.manmaru_yor_kinematics import ManmaruKinematics
    from isaaclab_arena_examples.library.robots.manmaru_yor_robot import capture_colors, make_manmaru_yor_cfg
    from isaaclab_arena_examples.library.reference.manmaru_yor_library_scene import create_manmaru_library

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
    cfg.init_state.joint_pos = {**initial, **{n: s * OPEN for side in ARM_JOINTS
                                              for n, s in zip(FINGER_JOINTS[side], (1, -1))}}
    cfg.actuators["fingers"].effort_limit_sim = FINGER_FORCE
    robot = Articulation(cfg)
    pad = sim_utils.RigidBodyMaterialCfg(static_friction=PAD_FRICTION, dynamic_friction=PAD_FRICTION)
    pad.func("/World/Materials/GripperPad", pad)
    from pxr import Usd, UsdPhysics, UsdShade

    # Colliders may be instance proxies, so bind on the finger bodies and let them inherit.
    material = UsdShade.Material(sim.stage.GetPrimAtPath("/World/Materials/GripperPad"))
    pads = [prim for prim in Usd.PrimRange(sim.stage.GetPrimAtPath(cfg.prim_path))
            if prim.GetName().endswith(("_finger_left_link", "_finger_right_link"))
            and prim.HasAPI(UsdPhysics.RigidBodyAPI)]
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
    report = {"success": False,
              "task": "library round: right arm shelves the returned book, left arm fetches a book to the checkout box",
              "scene": metadata, "robot": "Manmaru YOR (YOR + 2x reBot B601-DM)", "arm_for_book": ARM_FOR_BOOK,
              "limitations": [f"finger force {FINGER_FORCE} N (URDF 8 N) and pad friction {PAD_FRICTION}",
                              "base hovers 3 mm and follows root velocity commands; wheels are animated, not loaded",
                              "robot gravity disabled", "self collisions disabled",
                              "lift joint added to the official fixed mast model"],
              "phases": {}}
    step, max_base_error = 0, 0.0
    book_track = {name: [] for name in ARM_FOR_BOOK}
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
                        root_velocity=torch.tensor([[*linear, *(-4.0 * tilt)]], dtype=torch.float32))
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
                        for name in ARM_FOR_BOOK:
                            book_track[name].append([step * dt, *book_position(name)[:3].tolist()])
                arm_tracking = {side: float((robot.data.joint_pos.torch[0, [index[n] for n in names]]
                                             - targets[0, [index[n] for n in names]]).abs().max())
                                for side, names in ARM_JOINTS.items()}
                finger_q = {side: [round(float(robot.data.joint_pos.torch[0, index[n]]), 4) for n in FINGER_JOINTS[side]]
                            for side in ARM_JOINTS}
                report["phases"][segment.phase] = {
                    "end_time": step * dt, "base_goal": list(segment.base), "lift": segment.lift,
                    "base": robot.data.root_link_pose_w.torch[0, :3].tolist(),
                    "books": {name: book_position(name).tolist() for name in ARM_FOR_BOOK},
                    "arm_tracking_rad": arm_tracking, "finger_q": finger_q}
                summary = " ".join(f"{name}={np.round(book_position(name)[:3], 3).tolist()}" for name in ARM_FOR_BOOK)
                print(f"[manmaru] {segment.phase}: t={step * dt:.1f}s {summary} "
                      f"arm_err={ {k: round(v, 3) for k, v in arm_tracking.items()} } fingers={finger_q}", flush=True)
                if segment.phase == args.stop_after:
                    break
        assert args.stop_after is None, f"Stopped after {args.stop_after} for debugging."
        final = {name: book_position(name) for name in ARM_FOR_BOOK}
        upright = {name: float(Rotation.from_quat(pose[3:7]).apply([0, 0, 1])[2]) for name, pose in final.items()}
        lifted = {name: float(np.array(track)[:, 3].max() - track[0][3]) for name, track in book_track.items()}
        shelved, fetched = final["return_book"], final["fetch_book"]
        checks = {
            "returned_book_in_shelf_slot": bool(abs(shelved[0] - SHELVE_SLOT[0]) < 0.03
                                                and abs(shelved[1] - SHELVE_SLOT[1]) < 0.025
                                                and abs(shelved[2] - SHELVE_SLOT[2]) < 0.01),
            "returned_book_upright": bool(upright["return_book"] > np.cos(np.radians(10))),
            "fetched_book_in_checkout_box": bool(abs(fetched[0] - CHECKOUT_BOOK[0]) < BOX_HALF[0] - 0.08
                                                 and abs(fetched[1] - CHECKOUT_BOOK[1]) < BOX_HALF[1] - 0.02
                                                 and abs(fetched[2] - CHECKOUT_BOOK[2]) < 0.02),
            "fetched_book_upright": bool(upright["fetch_book"] > np.cos(np.radians(15))),
            "both_books_lifted_over_10cm": all(value > 0.10 for value in lifted.values()),
            "base_tracking_under_5cm": max_base_error < 0.05,
        }
        report.update(success=all(checks.values()), checks=checks,
                      final_book_poses={name: pose.tolist() for name, pose in final.items()},
                      book_up_axis_z=upright, book_lift_m=lifted, max_base_error_m=max_base_error)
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

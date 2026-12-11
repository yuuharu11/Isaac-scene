# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Manmaru YOR library tasks: shelve a returned book, or fetch a requested book to the checkout box.

The right reBot gripper holds the book by friction only. The base is a floating, gravity-free articulation
that hovers 3 mm above the floor and follows a holonomic path through root velocity commands (the swerve
modules are steered and spun to match but do not carry load). The right arm holds one elbow-up work pose
for the whole task: the lift sets the tool height and base motions slide the jaws in and out, so the held
book never swings through an arm reconfiguration.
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

TASKS = {"shelve": "return_book", "fetch": "fetch_book"}
"""Task name and the book it moves."""
HOVER = 0.003
"""Wheel clearance above the floor; the base is driven by root velocity, not wheel contact."""
GRIP_DEPTH = 0.025
"""Book centre ahead of the tool centre (fingertips); the gripper housing stays 2 cm off neighbouring spines."""
GRIP_ABOVE_CENTRE = 0.02
"""Tool centre above the book centre when grasping."""
OPEN, SQUEEZE = 0.03, 0.0
"""Finger joint magnitudes: open between neighbours, and closed 7 mm inside the 35 mm book."""
WORK_REACH = (0.475, -0.21, 0.20)
"""Right tool centre in the work pose, relative to the base (X, Y) and the mounting plate (Z)."""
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
    fingers: float | None = None
    settle: float = 0.0


def plate_offset(ik):
    """Return the mounting plate height above base_footprint at zero lift."""
    return float(ik.link_pose("mounting_plate", {})[2, 3])


def plan(ik, task):
    """Return the timed segments of a library task.

    Args:
        ik: ManmaruKinematics instance.
        task: "shelve" or "fetch".

    Returns:
        Segments and the initial joint targets by name.
    """
    assert task in TASKS, f"Unknown task {task}"
    z0 = FLOOR_Z + HOVER
    plate0 = plate_offset(ik)
    names = {"left": LEFT_ARM_JOINTS, "right": RIGHT_ARM_JOINTS}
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

    def base_for(book):
        """Base position that puts the work-pose jaws GRIP_DEPTH behind a book centre."""
        return (book[0] - GRIP_DEPTH - WORK_REACH[0], book[1] - WORK_REACH[1])

    for side in ("left", "right"):
        state["q"][side] = stow_q(side, state["lift"])
    initial = {LIFT_JOINTS[0]: state["lift"]}
    for side in names:
        initial.update(dict(zip(names[side], map(float, state["q"][side]))))
    # Home-seeded elbow-up solution; the pose is fixed relative to the plate, so it holds at any lift.
    q_work, error = ik.solve("right", [WORK_REACH[0], WORK_REACH[1], plate0 + WORK_REACH[2]], 0.0, restarts=0)
    assert error < 0.002, f"Work pose unreachable ({error:.4f} m)"
    segments = []

    def move(phase, duration, base=None, lift=None, fingers=None, settle=0.0):
        """Append a base, lift and finger motion with the arms held."""
        base = state["base"] if base is None else base
        lift = state["lift"] if lift is None else lift
        segments.append(Segment(phase, duration, tuple(base), lift, {}, fingers, settle))
        state["base"], state["lift"] = tuple(base), lift

    def joint_move(phase, duration, q, lift=None, side="right"):
        """Append a joint-space arm move, optionally with a lift change."""
        lift = state["lift"] if lift is None else lift
        segments.append(Segment(phase, duration, state["base"], lift, {side: np.linspace(state["q"][side], q, 25)}))
        state["q"][side], state["lift"] = q, lift

    move("start", 1.5, fingers=OPEN)
    if task == "fetch":
        grip_lift = lift_for(FETCH_BOOK[2] + GRIP_ABOVE_CENTRE)
        shelf = base_for(FETCH_BOOK)
        box = base_for(CHECKOUT_BOOK)
        joint_move("ready_arm", 2.5, q_work, lift=grip_lift)
        move("drive_to_shelf", 6.0, base=(shelf[0] - 0.35, shelf[1]))
        move("insert_jaws", 3.0, base=shelf, settle=0.5)
        move("grip", 1.5, fingers=SQUEEZE, settle=0.5)
        move("lift_book", 1.0, lift=grip_lift + 0.02)
        move("pull_out", 4.0, base=(0.30, shelf[1]))
        move("raise_to_carry", 2.0, lift=lift_for(CARRY_TCP_Z))
        move("drive_to_counter", 9.0, base=(0.30, box[1]))
        move("align_with_box", 1.5, base=box)
        move("lower_into_box", 2.0, lift=lift_for(CHECKOUT_BOOK[2] + GRIP_ABOVE_CENTRE + 0.005), settle=0.5)
        move("release", 1.5, fingers=OPEN, settle=0.5)
        move("withdraw", 2.0, base=(box[0] - 0.15, box[1]))
    else:
        pick_lift = lift_for(RETURN_BOX_BOOK[2] + GRIP_ABOVE_CENTRE)
        pick = base_for(RETURN_BOX_BOOK)
        slot = base_for(SHELVE_SLOT)
        joint_move("ready_arm", 2.5, q_work, lift=pick_lift)
        move("drive_to_counter", 5.0, base=(pick[0] - 0.17, pick[1]))
        move("insert_jaws", 2.5, base=pick, settle=0.5)
        move("grip", 1.5, fingers=SQUEEZE, settle=0.5)
        move("lift_book", 2.0, lift=lift_for(CARRY_TCP_Z))
        move("back_off", 1.5, base=(0.25, pick[1]))
        move("drive_to_shelf", 9.0, base=(0.30, slot[1]))
        # Book bottom 8 mm above the shelf board before sliding in.
        move("lower_to_slot", 2.0, lift=lift_for(SHELVE_SLOT[2] + GRIP_ABOVE_CENTRE + 0.008))
        move("insert_book", 4.5, base=slot, settle=0.5)
        move("release", 1.5, fingers=OPEN, settle=0.5)
        move("withdraw", 2.5, base=(slot[0] - 0.35, slot[1]))
    joint_move("stow_arm", 2.5, stow_q("right", state["lift"] + 0.04), lift=state["lift"] + 0.04)
    move("leave", 3.0, base=(state["base"][0] - 0.25, state["base"][1]), lift=0.15)
    move("done", 2.0)
    return segments, initial


def parse_args():
    """Parse arguments before launching Isaac Sim."""
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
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
    """Execute one library task and record measured poses."""
    import torch
    from scipy.spatial.transform import Rotation

    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation

    from isaaclab_arena_examples.library.common.crowded_capture import GenericCapture
    from isaaclab_arena_examples.library.robots.manmaru_yor_kinematics import ManmaruKinematics
    from isaaclab_arena_examples.library.robots.manmaru_yor_robot import capture_colors, make_manmaru_yor_cfg
    from isaaclab_arena_examples.library.reference.manmaru_yor_library_scene import create_manmaru_library

    ik = ManmaruKinematics()
    segments, initial = plan(ik, args.task)
    animator = SwerveAnimator(ik)
    dt = 1 / 240
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt, device="cpu", use_fabric=False))
    books, metadata = create_manmaru_library(sim)
    z0 = FLOOR_Z + HOVER
    cfg = make_manmaru_yor_cfg(position=(*segments[0].base, z0))
    cfg.spawn.articulation_props.fix_root_link = False
    cfg.spawn.activate_contact_sensors = False
    cfg.init_state.joint_pos = {**initial, **{n: s * OPEN for n, s in zip(FINGER_JOINTS["right"], (1, -1))},
                                **{n: s * OPEN for n, s in zip(FINGER_JOINTS["left"], (1, -1))}}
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
    book = books[TASKS[args.task]]
    capture = GenericCapture(sim, robot, books, args.output_dir, 30, color_reader=capture_colors)
    titles = {"shelve": "shelve: return box -> bookcase A top row", "fetch": "fetch: bookcase B top row -> checkout box"}
    report = {"success": False, "task": titles[args.task], "scene": metadata, "robot": "Manmaru YOR (YOR + 2x reBot B601-DM)",
              "limitations": [f"finger force {FINGER_FORCE} N (URDF 8 N) and pad friction {PAD_FRICTION}",
                              "base hovers 3 mm and follows root velocity commands; wheels are animated, not loaded",
                              "robot gravity disabled", "self collisions disabled",
                              "lift joint added to the official fixed mast model"],
              "phases": {}}
    step, max_base_error, book_track = 0, 0.0, []
    targets = q.clone()
    fingers = OPEN
    try:
        with torch.inference_mode():
            for number, segment in enumerate(segments):
                start_base = np.asarray(segments[max(0, number - 1)].base, dtype=float)
                start_lift = float(targets[0, index[LIFT_JOINTS[0]]])
                start_fingers = fingers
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
                        for name, value in zip(LEFT_ARM_JOINTS if side == "left" else RIGHT_ARM_JOINTS, joint):
                            targets[0, index[name]] = float(value)
                    if segment.fingers is not None:
                        fingers = start_fingers + (segment.fingers - start_fingers) * s
                        for name, sign in zip(FINGER_JOINTS["right"], (1, -1)):
                            targets[0, index[name]] = sign * fingers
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
                        finger_q = [float(robot.data.joint_pos.torch[0, index[n]]) for n in FINGER_JOINTS["right"]]
                        book_track.append([step * dt, *book.data.root_link_pose_w.torch[0, :3].tolist(), *finger_q,
                                           segment.phase])
                book_pose = book.data.root_link_pose_w.torch[0].numpy()
                report["phases"][segment.phase] = {
                    "end_time": step * dt, "base_goal": list(segment.base), "lift": segment.lift,
                    "base": robot.data.root_link_pose_w.torch[0, :3].tolist(), "book": book_pose.tolist()}
                arm = [index[n] for n in RIGHT_ARM_JOINTS]
                tracking = float((robot.data.joint_pos.torch[0, arm] - targets[0, arm]).abs().max())
                finger_q = [round(float(robot.data.joint_pos.torch[0, index[n]]), 4) for n in FINGER_JOINTS["right"]]
                finger_t = [round(float(targets[0, index[n]]), 4) for n in FINGER_JOINTS["right"]]
                tips = [np.round(robot.data.body_link_pose_w.torch[0, robot.body_names.index(f"right_finger_{k}_link"), :3]
                                 .numpy(), 3).tolist() for k in ("left", "right")]
                report["phases"][segment.phase].update(arm_tracking_rad=tracking, finger_q=finger_q, finger_target=finger_t)
                print(f"[manmaru] {segment.phase}: t={step * dt:.1f}s book={np.round(book_pose[:3], 3).tolist()} "
                      f"arm_err={tracking:.3f} fingers={finger_q}/{finger_t} finger_links={tips}", flush=True)
                if segment.phase == args.stop_after:
                    break
        assert args.stop_after is None, f"Stopped after {args.stop_after} for debugging."
        final = book.data.root_link_pose_w.torch[0].numpy()
        upright = Rotation.from_quat(final[3:7]).apply([0, 0, 1])[2]
        track = np.array([row[:4] for row in book_track], dtype=float)
        lifted = track[:, 3].max() - track[0, 3]
        if args.task == "fetch":
            checks = {
                "book_in_checkout_box": bool(abs(final[0] - CHECKOUT_BOOK[0]) < BOX_HALF[0] - 0.08
                                             and abs(final[1] - CHECKOUT_BOOK[1]) < BOX_HALF[1] - 0.02
                                             and abs(final[2] - CHECKOUT_BOOK[2]) < 0.02),
                "book_upright": bool(upright > np.cos(np.radians(15))),
            }
        else:
            checks = {
                "book_in_shelf_slot": bool(abs(final[0] - SHELVE_SLOT[0]) < 0.03 and abs(final[1] - SHELVE_SLOT[1]) < 0.025
                                           and abs(final[2] - SHELVE_SLOT[2]) < 0.01),
                "book_upright": bool(upright > np.cos(np.radians(10))),
            }
        checks.update(book_lifted_over_10cm=bool(lifted > 0.10), base_tracking_under_5cm=max_base_error < 0.05)
        report.update(success=all(checks.values()), checks=checks, final_book_pose=final.tolist(),
                      book_up_axis_z=float(upright), max_base_error_m=max_base_error)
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

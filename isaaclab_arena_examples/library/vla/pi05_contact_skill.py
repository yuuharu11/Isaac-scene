# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Use pi05 only for grasp or insertion, with measured handback to classical control."""

import hashlib
import json
import numpy as np
import os
import subprocess
import time
from pathlib import Path

from isaaclab_arena_examples.library.vla.pi05_hybrid import RenderScene, bounded_target, observation, wait_for

_RUNTIME_SOURCE = Path(__file__).read_bytes()


def contact_role(phase):
    """Map each policy entry phase to its bounded skill and handback phase."""
    return {
        "grip_loan": ("grasp", "right", "loan_book", "loan_raise"),
        "return_insert": ("return", "left", "return_book", "return_withdraw"),
    }[phase]


def contact_plan(phases):
    """Remove return stages covered by one insertion/seat/release policy call."""
    return [p for p in phases if p["name"] not in ("return_seat", "release_return")]


def write_contact_report(path, report):
    """Preserve numpy-derived physical measurements as ordinary JSON values."""

    def encode(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f"Unsupported contact report value: {type(value)}")

    serialized = json.dumps(report, indent=2, default=encode)
    Path(path).write_text(serialized + "\n")
    return json.loads(serialized)


def contact_ready(
    role, forces, linear_speed, angular_speed, near_contact, position_error, bottom_error, upright, opening
):
    """Require physical evidence rather than elapsed time for handing control back."""
    assert role in ("grasp", "return")
    stable = linear_speed < 0.01 and angular_speed < 0.05
    if role == "grasp":
        return bool(stable and near_contact and min(forces) > 0.05)
    return bool(
        stable
        and position_error < 0.015
        and abs(bottom_error) < 0.005
        and upright > np.cos(np.deg2rad(8))
        and max(forces) < 0.05
        and opening > 0.022
    )


def seated_ready(position_error, bottom_error, upright, linear_speed, angular_speed):
    """Unlock policy release only after the book is supported and stable at its slot."""
    return bool(
        position_error < 0.015
        and abs(bottom_error) < 0.005
        and upright > np.cos(np.deg2rad(8))
        and linear_speed < 0.01
        and angular_speed < 0.05
    )


class ContactPolicyClient:
    """Keep the custom policy resident in its isolated environment for one contact skill."""

    def __init__(self, args, capture, role):
        from isaaclab_arena_examples.library.common.render_video import LibraryRenderer

        self.directory = args.output_dir / ("pi05_" + role)
        self.directory.mkdir()
        self.capture, self.index = capture, 0
        self.renderer = LibraryRenderer(
            RenderScene(capture.geometry, body_paths=np.asarray(capture.body_paths)), 640, 480
        )
        environment = os.environ.copy()
        environment.pop("LD_LIBRARY_PATH", None)
        environment.update(
            PYTHONPATH=f"{Path(__file__).resolve().parents[3]}:{args.pi05_openpi}/src",
            OPENPI_DATA_HOME="/tmp/library-vla-pilot/openpi-cache",
            HF_HOME=str(self.directory / "hf-cache"),
            JAX_ENABLE_COMPILATION_CACHE="false",
            JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES="none",
            XLA_PYTHON_CLIENT_MEM_FRACTION="0.65",
        )
        prompt = (
            "Grasp the book with the white tag."
            if role == "grasp"
            else "Insert the held book into the empty shelf space, seat it, and release it."
        )
        self.instruction = prompt
        self.log = (self.directory / "worker.log").open("w")
        self.process = subprocess.Popen(
            [
                str(args.pi05_python),
                "-m",
                "isaaclab_arena_examples.library.vla.pi05_worker",
                "--checkpoint",
                str(args.pi05_checkpoint),
                "--directory",
                str(self.directory),
                "--instruction",
                prompt,
            ],
            env=environment,
            stdout=self.log,
            stderr=subprocess.STDOUT,
        )
        self.calls = []

    def infer(self, robot, tools, step):
        from PIL import Image

        from isaaclab_arena_examples.library.vla.export_vla_episode import FIXED_CAMERAS

        wait_for(self.directory / "ready.json", self.process, 180)
        started = time.perf_counter()
        poses, images = self.capture.read_poses(), {}
        for name, (eye, target, fov) in FIXED_CAMERAS.items():
            self.renderer.camera_eye, self.renderer.camera_target, self.renderer.fov = eye, target, fov
            self.renderer.set_camera()
            images[name] = self.renderer.render(poses)
            if self.index == 0:
                Image.fromarray(images[name]).save(self.directory / f"entry-{name}.png")
        temporary = self.directory / "request-tmp.npz"
        np.savez(temporary, state=observation(robot, tools), **images)
        os.replace(temporary, self.directory / f"request-{self.index:06d}.npz")
        response = self.directory / f"response-{self.index:06d}.npz"
        wait_for(response, self.process, 180 if self.index == 0 else 30)
        with np.load(response) as result:
            actions = result["actions"].copy()
            self.calls.append(
                dict(step=step, inference_s=float(result["inference_s"]), wall_s=time.perf_counter() - started)
            )
        self.index += 1
        return actions

    def close(self):
        (self.directory / "stop").touch()
        self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.log.close()


def advance_recorded_step(args, context, step, phase):
    """Advance exactly one physics interval and keep the regular observation cadence."""
    from isaaclab_arena_examples.library.s1.s1_mobile_spatula import read_motion_record

    if context["recorder"] is not None:
        context["recorder"].command(step, phase)
    context["clock"][0] = step + 1
    context["sim"].step(render=False)
    context["robot"].update(args.dt)
    for item in context["books"].values():
        item.update(args.dt)
    for state in context["tools"].values():
        state["tool"].update(args.dt)
        for sensor in state["sensors"]:
            sensor.update(args.dt)
    step += 1
    context["motion_audit"].update(step, phase)
    if step % context["capture"].stride == 0:
        if context["recorder"] is not None:
            context["recorder"].observe(step)
        record = read_motion_record(
            context["robot"],
            context["books"],
            context["tools"],
            context["q"],
            context["target_names"],
            phase,
            step,
            args.dt,
            context["initial_neighbors"],
        )
        context["trace"].append(record)
        context["capture"].record(step, phase, record, time_s=step * args.dt)
    return step


def settle_classical_reach(args, context, side):
    """Hold the classical reach until measured error and speed stay small for 0.25 s."""
    from isaaclab_arena_examples.library.probes.dual_spatula_probe import pose
    from isaaclab_arena_examples.library.s1.s1_mobile_control import control_tools

    step, quiet = context["step"], 0.0
    state = context["tools"][side]
    for _ in range(round(2 / args.dt)):
        control_tools(
            context["robot"],
            context["tools"],
            context["q"],
            context["ik"],
            context["lift"],
            step,
            args.dt,
            args.arm_control_period,
        )
        context["wheels"].command(context["base_goal"], context["q"], args.dt)
        step = advance_recorded_step(args, context, step, "classical_contact_settle")
        error = np.linalg.norm(pose(state["tool"])[:3] - state["goal"])
        speed = np.linalg.norm(state["tool"].data.root_com_vel_w.torch[0, :3].numpy())
        quiet = quiet + args.dt if error < 0.003 and speed < 0.01 else 0.0
        if quiet >= 0.25:
            return step
    assert False, f"Classical reach did not settle: error={error:.6f}m speed={speed:.6f}m/s"


def confirm_classically(args, context, side, book_name, role, initial_tool):
    """Hold an observed contact event classically and require 0.5 s of physical stability."""
    from scipy.spatial.transform import Rotation

    from isaaclab_arena_examples.library.probes.dual_spatula_probe import pose
    from isaaclab_arena_examples.library.s1.s1_mobile_control import control_tools

    state = context["tools"][side]
    context["confirmation_samples"] = []
    actual = pose(state["tool"])
    state.update(
        goal=actual[:3].copy(),
        rotation=Rotation.from_quat(actual[3:]),
        correction=np.zeros(3),
        angular_correction=np.zeros(3),
        opening=0.015 if role == "grasp" else 0.025,
    )
    ids = [context["robot"].joint_names.index(f"{side}_arm_joint{i}") for i in range(1, 8)]
    context["q"][0, ids] = context["robot"].data.joint_pos.torch[0, ids].clone()
    step, quiet = context["confirmation_entry_step"], 0.0
    book = context["books"][book_name]
    previous = pose(book)
    target = np.asarray(context["metadata"]["catalog"][book_name]["target"])
    target_index = context["target_names"].index(book_name)
    for _ in range(round(2 / args.dt)):
        control_tools(
            context["robot"],
            context["tools"],
            context["q"],
            context["ik"],
            context["lift"],
            step,
            args.dt,
            args.arm_control_period,
        )
        context["wheels"].command(context["base_goal"], context["q"], args.dt)
        step = advance_recorded_step(args, context, step, "classical_" + role + "_confirmation")
        current = pose(book)
        rotation = Rotation.from_quat(current[3:])
        linear = float(np.linalg.norm(current[:3] - previous[:3]) / args.dt)
        angular = float((rotation * Rotation.from_quat(previous[3:]).inv()).magnitude() / args.dt)
        previous = current
        forces = [
            float(np.linalg.norm(s.data.force_matrix_w.torch[0, 0, target_index].numpy())) for s in state["sensors"]
        ]
        bottom = current[2] - np.abs(rotation.as_matrix()[2]) @ (np.asarray(context["metadata"]["book_size"]) / 2)
        ready = contact_ready(
            role,
            forces,
            linear,
            angular,
            np.linalg.norm(pose(state["tool"])[:3] - initial_tool[:3]) < 0.025,
            np.linalg.norm(current[:3] - target),
            bottom - context["metadata"]["catalog"][book_name]["surface_z"],
            rotation.as_matrix()[2, 2],
            min(abs(state["tool"].data.joint_pos.torch[0].numpy())),
        )
        quiet = quiet + args.dt if ready else 0.0
        if step % context["capture"].stride == 0:
            context["confirmation_samples"].append(
                dict(step=step, forces=forces, quiet_s=quiet, linear_speed=linear, angular_speed=angular)
            )
        if context["motion_audit"].max_neighbor_displacement_m > 0.005:
            return step, quiet, False, "neighbor_motion_over_5mm"
        if quiet >= 0.5:
            return step, quiet, True, "measured_contact_complete"
    return step, quiet, False, "classical_confirmation_timeout"


def run_skill(args, context):
    """Run one nine-channel contact skill and return only after measured completion."""
    import torch
    from scipy.spatial.transform import Rotation

    from isaaclab_arena_examples.library.probes.dual_spatula_probe import pose
    from isaaclab_arena_examples.library.s1.s1_mobile_control import control_tools, set_grasp_force_limit

    role, side, book_name, next_phase = contact_role(context["name"])
    runtime_source = _RUNTIME_SOURCE
    (args.output_dir / "contact_runtime_source.py").write_bytes(runtime_source)
    robot, tools, books, q = [context[n] for n in ("robot", "tools", "books", "q")]
    state, book = tools[side], books[book_name]
    ids = [robot.joint_names.index(f"{side}_arm_joint{i}") for i in range(1, 8)]
    limits = [context["ik"].by_name[robot.joint_names[i]].find("limit") for i in ids]
    lower, upper, velocity = [np.array([float(e.get(k)) for e in limits]) for k in ("lower", "upper", "velocity")]
    offset = 25 if side == "left" else 27
    step = settle_classical_reach(args, context, side)
    start_step = step
    base = pose(robot)
    assert np.linalg.norm(base[:2] - context["base_goal"]) < 0.006, "Base has not arrived."
    assert abs(Rotation.from_quat(base[3:]).as_euler("xyz")[2]) < 0.03, "Base is not facing the shelf."
    assert np.linalg.norm(robot.data.root_com_vel_w.torch[0, :2].numpy()) < 0.015, "Base is not stationary."
    initial_tool = pose(state["tool"])
    assert np.linalg.norm(initial_tool[:3] - state["goal"]) < 0.003, "Classical reach has not settled."
    initial_relative = Rotation.from_quat(initial_tool[3:]).inv().apply(pose(book)[:3] - initial_tool[:3])
    assert role != "return" or state["held"] == book_name, "Return book is not held."
    state["active"] = book_name
    set_grasp_force_limit(
        tools, dict(name="pi05_" + role, action="close", book=book_name, side=side), args.jaw_force, args.loan_jaw_force
    )
    previous = q[0, ids].numpy().copy()
    jaw_previous = state["tool"].data.joint_pos_target.torch[0].numpy().copy()
    target_index = context["target_names"].index(book_name)
    previous_book = pose(book)
    initial_book = previous_book.copy()
    target = np.asarray(context["metadata"]["catalog"][book_name]["target"])
    quiet, modified, success, reason = 0.0, 0, False, "contact_timeout"
    support_quiet, release_unlocked_step, grip_guard_modified = 0.0, None, 0
    client = ContactPolicyClient(args, context["capture"], role)
    samples = []
    try:
        for chunk in range(int(np.ceil(args.pi05_duration / (48 * args.dt)))):
            print(f"[contact] {role} chunk={chunk} quiet_s={quiet:.3f}", flush=True)
            for action in client.infer(robot, tools, step):
                values, count = bounded_target(action[ids], previous, lower, upper, velocity, args.dt)
                q[0, ids], previous = torch.tensor(values, dtype=q.dtype), values
                modified += count
                last_requested_jaw_target = action[offset : offset + 2].copy()
                jaw_command = last_requested_jaw_target
                if role == "return" and release_unlocked_step is None:
                    grip_guard_modified += int(np.count_nonzero(abs(jaw_command - np.array([-0.015, 0.015])) > 1e-7))
                    jaw_command = np.array([-0.015, 0.015])
                values, count = bounded_target(
                    jaw_command,
                    jaw_previous,
                    np.array([-0.06, 0.015]),
                    np.array([-0.015, 0.06]),
                    np.full(2, 0.015),
                    args.dt,
                )
                jaw_previous = values
                modified += count
                control_tools(
                    robot,
                    tools,
                    q,
                    context["ik"],
                    context["lift"],
                    step,
                    args.dt,
                    args.arm_control_period,
                    sides=("left" if side == "right" else "right",),
                )
                state["tool"].set_joint_position_target_index(target=torch.tensor(values, dtype=q.dtype).reshape(1, 2))
                state["tool"].write_data_to_sim()
                context["wheels"].command(context["base_goal"], q, args.dt)
                phase_name = "pi05_" + role
                step = advance_recorded_step(args, context, step, phase_name)
                current = pose(book)
                rotation = Rotation.from_quat(current[3:])
                linear = float(np.linalg.norm(current[:3] - previous_book[:3]) / args.dt)
                angular = float((rotation * Rotation.from_quat(previous_book[3:]).inv()).magnitude() / args.dt)
                previous_book = current
                forces = [
                    float(np.linalg.norm(sensor.data.force_matrix_w.torch[0, 0, target_index].numpy()))
                    for sensor in state["sensors"]
                ]
                bottom = current[2] - np.abs(rotation.as_matrix()[2]) @ (
                    np.asarray(context["metadata"]["book_size"]) / 2
                )
                if role == "return" and release_unlocked_step is None:
                    supported = seated_ready(
                        np.linalg.norm(current[:3] - target),
                        bottom - context["metadata"]["catalog"][book_name]["surface_z"],
                        rotation.as_matrix()[2, 2],
                        linear,
                        angular,
                    )
                    support_quiet = support_quiet + args.dt if supported else 0.0
                    if support_quiet >= 0.25:
                        release_unlocked_step = step
                ready = contact_ready(
                    role,
                    forces,
                    linear,
                    angular,
                    np.linalg.norm(pose(state["tool"])[:3] - initial_tool[:3]) < 0.025,
                    np.linalg.norm(current[:3] - target),
                    bottom - context["metadata"]["catalog"][book_name]["surface_z"],
                    rotation.as_matrix()[2, 2],
                    min(abs(state["tool"].data.joint_pos.torch[0].numpy())),
                )
                quiet = quiet + args.dt if ready else 0.0
                tool_pose = pose(state["tool"])
                relative = Rotation.from_quat(tool_pose[3:]).inv().apply(current[:3] - tool_pose[:3])
                surface = context["metadata"]["catalog"][book_name]
                if role == "grasp" and bottom < surface["source_surface_z"] - 0.005:
                    reason = "book_below_source_support"
                if (
                    role == "return"
                    and np.linalg.norm(relative - initial_relative) > 0.01
                    and np.linalg.norm(current[:3] - target) > 0.015
                ):
                    reason = "held_book_slip_over_10mm_before_seating"
                if step % context["capture"].stride == 0:
                    samples.append(
                        dict(step=step, forces=forces, quiet_s=quiet, linear_speed=linear, angular_speed=angular)
                    )
                if context["motion_audit"].max_neighbor_displacement_m > 0.005:
                    reason = "neighbor_motion_over_5mm"
                if reason != "contact_timeout":
                    break
                if ready:
                    reason = "contact_candidate"
                    break
            if success or reason != "contact_timeout":
                break
    finally:
        client.close()
    policy_end_step = step
    candidate_forces = forces.copy() if reason == "contact_candidate" else None
    if reason == "contact_candidate":
        context["confirmation_entry_step"] = step
        step, quiet, success, reason = confirm_classically(args, context, side, book_name, role, initial_tool)
    if success:
        state["held"] = book_name if role == "grasp" else None
        state["opening"] = 0.015 if role == "grasp" else 0.025
        actual = pose(state["tool"])
        state.update(
            goal=actual[:3].copy(),
            rotation=Rotation.from_quat(actual[3:]),
            correction=np.zeros(3),
            angular_correction=np.zeros(3),
        )
        q[0, ids] = robot.data.joint_pos.torch[0, ids].clone()
        if role == "return":
            for phase in context["phases"]:
                if phase["name"] == next_phase:
                    phase["tool_displacement"] = [-0.20, 0.0, 0.0]
    report = dict(
        runtime_source_sha256=hashlib.sha256(runtime_source).hexdigest(),
        policy_end_step=policy_end_step,
        candidate_forces=candidate_forces,
        confirmation_controller="classical_pose_and_force_hold",
        confirmation_samples=context.get("confirmation_samples", []),
        release_unlocked_step=release_unlocked_step,
        grip_guard_modified_channels=grip_guard_modified,
        role=role,
        instruction=client.instruction,
        success=success,
        reason=reason,
        entry_step=start_step,
        final_step=step,
        next_classical_phase=next_phase,
        quiet_s=quiet,
        modified_channels=modified,
        calls=client.calls,
        samples=samples,
        active_channels=9,
        inactive_arm="classical_hold",
        physics_paused_during_inference=True,
        final_forces=[
            float(np.linalg.norm(s.data.force_matrix_w.torch[0, 0, target_index].numpy())) for s in state["sensors"]
        ],
        final_book_pose=pose(book),
        initial_book_pose=initial_book,
        final_tool_pose=pose(state["tool"]),
        initial_tool_pose=initial_tool,
        final_bottom_m=pose(book)[2]
        - np.abs(Rotation.from_quat(pose(book)[3:]).as_matrix()[2])
        @ (np.asarray(context["metadata"]["book_size"]) / 2),
        neighbor_motion_m=context["motion_audit"].max_neighbor_displacement_m,
        last_requested_jaw_target=last_requested_jaw_target,
        last_policy_applied_jaw_target=jaw_previous,
        last_jaw_target=state["tool"].data.joint_pos_target.torch[0].numpy(),
    )
    return write_contact_report(args.output_dir / f"contact_{role}.json", report)

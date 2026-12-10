# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Hand over shelf manipulation to pi05 while classical control holds the base."""

import json
import numpy as np
import os
import subprocess
import time
from pathlib import Path


class RenderScene(dict):
    """Expose the NPZ geometry protocol without saving an intermediate archive."""

    @property
    def files(self):
        return list(self)


def bounded_target(desired, previous, lower, upper, speed, dt):
    """Bound a finite position target by authored limits and velocity.

    Args:
        desired: Predicted joint positions.
        previous: Previous applied targets.
        lower: Authored lower joint limits.
        upper: Authored upper joint limits.
        speed: Positive joint speed limits.
        dt: Physics interval.

    Returns:
        Bounded targets and count of modified channels.
    """
    assert np.isfinite(desired).all(), "Nonfinite pi05 action."
    limited = np.clip(desired, lower, upper)
    limited = previous + np.clip(limited - previous, -speed * dt, speed * dt)
    return limited, int(np.count_nonzero(np.abs(limited - desired) > 1e-7))


def observation(robot, tools):
    """Return measured motor state in the training adapter's 29-channel order.

    Args:
        robot: S1 articulation.
        tools: Left/right tool dictionaries.

    Returns:
        Position state with driving-wheel entries replaced by measured velocity.
    """
    state = robot.data.joint_pos.torch[0].numpy().copy()
    for i, name in enumerate(robot.joint_names):
        if name.startswith("wheel_driving_"):
            state[i] = robot.data.joint_vel.torch[0, i].item()
    return np.concatenate([state, *[tools[s]["tool"].data.joint_pos.torch[0].numpy() for s in ("left", "right")]])


def wait_for(path, process, timeout):
    """Wait for one private worker response or raise with its failure status.

    Args:
        path: Expected atomic response file.
        process: Local worker process.
        timeout: Maximum wall-clock seconds.
    """
    deadline = time.monotonic() + timeout
    while not path.exists():
        assert process.poll() is None, f"pi05 worker exited with {process.returncode}; see worker.log"
        assert time.monotonic() < deadline, f"pi05 worker timed out: {path.name}"
        time.sleep(0.02)


def run_contact(args, context):
    """Run closed-loop policy chunks after the measured classical shelf arrival.

    Args:
        args: Full-scene runtime options, including the isolated OpenPI environment.
        context: Existing simulation objects and audit accumulators.

    Returns:
        Handoff, command-intervention and measured outcome report.
    """
    import torch
    from scipy.spatial.transform import Rotation

    from PIL import Image

    from isaaclab_arena_examples.library.probes.dual_spatula_probe import pose
    from isaaclab_arena_examples.library.vla.export_vla_episode import FIXED_CAMERAS
    from isaaclab_arena_examples.library.common.render_video import LibraryRenderer
    from isaaclab_arena_examples.library.s1.s1_mobile_spatula import read_motion_record

    robot, tools, books = [context[key] for key in ("robot", "tools", "books")]
    sim, capture, wheels = [context[key] for key in ("sim", "capture", "wheels")]
    q, ik, step = [context[key] for key in ("q", "ik", "step")]
    directory = args.output_dir / "pi05"
    directory.mkdir()
    base = pose(robot)
    distance = float(np.linalg.norm(base[:2] - context["base_goal"]))
    yaw = float(Rotation.from_quat(base[3:]).as_euler("xyz")[2])
    speed = float(np.linalg.norm(robot.data.root_com_vel_w.torch[0, :2].numpy()))
    assert distance < 0.006 and abs(yaw) < 0.03 and speed < 0.015, "Shelf handoff has not settled."
    assert tools["left"]["held"] == "return_book", "Classical pickup has not completed."
    scene = RenderScene(capture.geometry, body_paths=np.asarray(capture.body_paths))
    renderer = LibraryRenderer(scene, 640, 480)
    controlled = [i for i, n in enumerate(robot.joint_names) if "arm_joint" in n or n == "torso_lift_joint1"]
    limits = [ik.by_name[robot.joint_names[i]].find("limit") for i in controlled]
    lower = np.asarray([float(limit.get("lower")) for limit in limits])
    upper = np.asarray([float(limit.get("upper")) for limit in limits])
    velocities = np.asarray([float(limit.get("velocity")) for limit in limits])
    previous = q[0, controlled].numpy().copy()
    jaw_previous = {s: t["tool"].data.joint_pos_target.torch[0].numpy().copy() for s, t in tools.items()}
    tool_initial = pose(tools["left"]["tool"])
    relative_initial = (
        Rotation.from_quat(tool_initial[3:]).inv().apply(pose(books["return_book"])[:3] - tool_initial[:3])
    )
    environment = os.environ.copy()
    environment.pop("LD_LIBRARY_PATH", None)
    environment.update(
        PYTHONPATH=f"{Path(__file__).resolve().parents[3]}:{args.pi05_openpi}/src",
        OPENPI_DATA_HOME=str(directory / "cache"),
        HF_HOME=str(directory / "hf-cache"),
        JAX_ENABLE_COMPILATION_CACHE="false",
        JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES="none",
        XLA_PYTHON_CLIENT_MEM_FRACTION="0.65",
    )
    command = [
        str(args.pi05_python),
        "-m",
        "isaaclab_arena_examples.library.vla.pi05_worker",
        "--checkpoint",
        str(args.pi05_checkpoint),
        "--directory",
        str(directory),
        "--instruction",
        args.pi05_instruction,
    ]
    policy_steps, interventions, max_slip = 0, 0, 0.0
    calls, stop_reason, released = [], "time_limit", False
    handoff_step = step
    with (directory / "worker.log").open("w") as log:
        process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_for(directory / "ready.json", process, 180)
            for chunk in range(int(np.ceil(args.pi05_duration / (48 * args.dt)))):
                started = time.perf_counter()
                poses = capture.read_poses()
                images = {}
                for name, (eye, target, fov) in FIXED_CAMERAS.items():
                    renderer.camera_eye, renderer.camera_target, renderer.fov = eye, target, fov
                    renderer.set_camera()
                    images[name] = renderer.render(poses)
                    if chunk == 0:
                        Image.fromarray(images[name]).save(directory / f"handoff-{name}.png")
                temporary = directory / "request-tmp.npz"
                np.savez(temporary, state=observation(robot, tools), **images)
                os.replace(temporary, directory / f"request-{chunk:06d}.npz")
                response = directory / f"response-{chunk:06d}.npz"
                wait_for(response, process, 180 if chunk == 0 else 30)
                with np.load(response) as result:
                    actions = result["actions"].copy()
                    calls.append(
                        dict(
                            chunk=chunk,
                            observation_step=step,
                            inference_s=float(result["inference_s"]),
                            observation_to_action_s=time.perf_counter() - started,
                        )
                    )
                print(f"[hybrid] pi05 chunk={chunk} sim_s={policy_steps*args.dt:.2f}", flush=True)
                for action in actions:
                    desired, modified = bounded_target(action[controlled], previous, lower, upper, velocities, args.dt)
                    q[0, controlled] = torch.tensor(desired, dtype=q.dtype)
                    previous = desired
                    interventions += modified
                    for side, offset in (("left", 25), ("right", 27)):
                        desired, modified = bounded_target(
                            action[offset : offset + 2],
                            jaw_previous[side],
                            np.array([-0.06, 0.015]),
                            np.array([-0.015, 0.06]),
                            np.full(2, 0.015),
                            args.dt,
                        )
                        jaw_previous[side] = desired
                        interventions += modified
                        tool = tools[side]["tool"]
                        tool.set_joint_position_target_index(target=torch.tensor(desired, dtype=q.dtype).reshape(1, 2))
                        tool.write_data_to_sim()
                    wheels.command(context["base_goal"], q, args.dt)
                    if context["recorder"] is not None:
                        context["recorder"].command(step, "pi05_autonomous")
                    context["clock"][0] = step + 1
                    sim.step(render=False)
                    robot.update(args.dt)
                    for book in books.values():
                        book.update(args.dt)
                    for state in tools.values():
                        state["tool"].update(args.dt)
                        for sensor in state["sensors"]:
                            sensor.update(args.dt)
                    step += 1
                    policy_steps += 1
                    context["motion_audit"].update(step, "pi05_autonomous")
                    if context["recorder"] is not None and step % capture.stride == 0:
                        context["recorder"].observe(step)
                    if step % capture.stride == 0:
                        record = read_motion_record(
                            robot,
                            books,
                            tools,
                            q,
                            context["target_names"],
                            "pi05_autonomous",
                            step,
                            args.dt,
                            context["initial_neighbors"],
                        )
                        context["trace"].append(record)
                        capture.record(step, "pi05_autonomous", record, time_s=step * args.dt)
                    book_pose, tool_pose = pose(books["return_book"]), pose(tools["left"]["tool"])
                    relative = Rotation.from_quat(tool_pose[3:]).inv().apply(book_pose[:3] - tool_pose[:3])
                    slip = float(np.linalg.norm(relative - relative_initial))
                    max_slip = max(max_slip, slip)
                    target = np.asarray(context["metadata"]["catalog"]["return_book"]["target"])
                    at_target = np.linalg.norm(book_pose[:3] - target) < 0.025
                    if at_target and min(abs(tools["left"]["tool"].data.joint_pos.torch[0].numpy())) > 0.022:
                        released = True
                    if not released and slip > 0.01:
                        stop_reason = "held_book_slip_over_10mm"
                        break
                    if context["motion_audit"].max_neighbor_displacement_m > 0.005:
                        stop_reason = "unplanned_neighbor_motion_over_5mm"
                        break
                if stop_reason != "time_limit":
                    break
        finally:
            (directory / "stop").touch()
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    book_pose, tool_pose = pose(books["return_book"]), pose(tools["left"]["tool"])
    target_error = float(
        np.linalg.norm(book_pose[:3] - np.asarray(context["metadata"]["catalog"]["return_book"]["target"]))
    )
    task_success = bool(released and target_error < 0.025 and np.linalg.norm(tool_pose[:3] - book_pose[:3]) > 0.15)
    report = dict(
        checkpoint=str(args.pi05_checkpoint),
        instruction=args.pi05_instruction,
        handoff_step=handoff_step,
        final_step=step,
        base_distance_m=distance,
        base_yaw_rad=yaw,
        base_speed_m_s=speed,
        classical_pickup_and_navigation_completed=True,
        policy_steps=policy_steps,
        policy_sim_duration_s=policy_steps * args.dt,
        calls=calls,
        modified_position_channels=interventions,
        controlled_position_channels=len(controlled) + 4,
        stop_reason=stop_reason,
        max_return_relative_slip_m=max_slip,
        return_position_error_m=target_error,
        return_task_success=task_success,
        autonomous_release_detected=released,
        teacher_contact_phases_executed=False,
        base_controller="classical position hold",
        timing="Synchronous simulated-time chunks of 0.2s; physics paused during inference; not a real-time test.",
    )
    (args.output_dir / "hybrid_result.json").write_text(json.dumps(report, indent=2) + "\n")
    return report

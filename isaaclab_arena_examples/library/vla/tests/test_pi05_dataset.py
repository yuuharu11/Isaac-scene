# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check microstep labels, missing tails and diagnostic input exclusion."""

import h5py
import hashlib
import json
import numpy as np
from types import SimpleNamespace

import pytest

from isaaclab_arena_examples.library.vla.pi05_contact_skill import (
    contact_plan,
    contact_ready,
    contact_role,
    seated_ready,
    write_contact_report,
)
from isaaclab_arena_examples.library.vla.prepare_contact_pi05 import clip_bounds
from isaaclab_arena_examples.library.s1.s1_library_plan import full_plan
from isaaclab_arena_examples.library.s1.s1_mobile_spatula import select_run_phases


def test_task_routes_keep_real_navigation_before_contact():
    args = SimpleNamespace(
        demo_condition="baseline",
        probe_shelf=False,
        probe_high=False,
        stop_after="checkout_clear",
        contact_task="extract",
        pi05_checkpoint="checkpoint",
        pi05_mode="contact_only",
    )
    names = [p["name"] for p in select_run_phases(full_plan(), args)]
    assert names[:8] == [
        "settle",
        "travel_left_stow",
        "travel_right_stow",
        "drive_shelf_b_aisle",
        "drive_shelf_b",
        "raise_for_shelf_b",
        "loan_approach",
        "loan_reach",
    ]
    assert names[-1] == "checkout_clear" and "return_insert" not in names
    args.contact_task, args.stop_after = "return", None
    names = [p["name"] for p in select_run_phases(full_plan(), args)]
    assert "return_insert" in names and "return_withdraw" in names and names[-1] == "left_stow"
    assert "loan_approach" not in names


def test_physical_report_preserves_numpy_measurements(tmp_path):
    path = tmp_path / "contact.json"
    returned = write_contact_report(
        path, dict(samples=[dict(linear_speed=np.float32(0.01))], pose=np.arange(7, dtype=np.float32))
    )
    data = json.loads(path.read_text())
    assert json.loads(json.dumps(returned)) == data
    assert np.isclose(data["samples"][0]["linear_speed"], 0.01)
    assert data["pose"] == list(range(7))


def test_contact_crop_excludes_partial_observations_and_classical_commands():
    phases = np.full(96, b"classical", dtype="S20")
    phases[20:90] = b"contact"
    source = {"commands/phase": phases, "commands/step": np.arange(96), "observations/step": np.arange(0, 97, 12)}
    observations, commands = clip_bounds(source, "contact", "contact")
    np.testing.assert_array_equal(source["observations/step"][observations], np.arange(24, 85, 12))
    np.testing.assert_array_equal(source["commands/step"][commands], np.arange(24, 84))
    assert set(phases[commands]) == {b"contact"}


from isaaclab_arena_examples.library.vla.pi05_dataset import LibraryPi05Dataset, motor_channels
from isaaclab_arena_examples.library.vla.pi05_hybrid import bounded_target


def test_contact_handback_requires_measured_grasp_and_return_support():
    values = dict(
        forces=[1.0, 1.0],
        linear_speed=0.0,
        angular_speed=0.0,
        near_contact=True,
        position_error=1.0,
        bottom_error=1.0,
        upright=1.0,
        opening=0.018,
    )
    assert contact_ready("grasp", **values)
    assert not contact_ready("grasp", **dict(values, forces=[1.0, 0.0]))
    assert not contact_ready("grasp", **dict(values, linear_speed=0.02))
    assert not contact_ready("return", **values)
    seated = dict(values, forces=[0.0, 0.0], position_error=0.001, bottom_error=0.001, opening=0.025)
    assert contact_ready("return", **seated)
    assert not contact_ready("return", **dict(seated, bottom_error=0.02))
    assert not contact_ready("return", **dict(seated, forces=[1.0, 0.0]))
    assert not contact_ready("return", **dict(seated, upright=0.5))


def test_contact_plan_preserves_classical_continuation():
    names = [
        "return_align",
        "return_insert",
        "return_seat",
        "release_return",
        "return_withdraw",
        "loan_reach",
        "grip_loan",
        "loan_raise",
        "loan_extract",
    ]
    assert [p["name"] for p in contact_plan([dict(name=n) for n in names])] == [
        "return_align",
        "return_insert",
        "return_withdraw",
        "loan_reach",
        "grip_loan",
        "loan_raise",
        "loan_extract",
    ]
    assert contact_role("grip_loan") == ("grasp", "right", "loan_book", "loan_raise")
    assert contact_role("return_insert") == ("return", "left", "return_book", "return_withdraw")


def test_release_guard_does_not_unlock_before_supported_and_stable():
    assert seated_ready(0.001, 0.001, 1.0, 0.0, 0.0)
    assert not seated_ready(0.03, 0.001, 1.0, 0.0, 0.0)
    assert not seated_ready(0.001, 0.02, 1.0, 0.0, 0.0)
    assert not seated_ready(0.001, 0.001, 1.0, 0.02, 0.0)


def test_policy_target_enforces_both_position_and_speed_limits():
    target, changed = bounded_target(
        np.array([100.0, -100.0, 0.001]), np.zeros(3), np.full(3, -0.1), np.full(3, 0.1), np.ones(3), 0.01
    )
    np.testing.assert_allclose(target, [0.01, -0.01, 0.001])
    assert changed == 2
    with pytest.raises(AssertionError, match="Nonfinite"):
        bounded_target(np.array([np.nan]), np.zeros(1), np.zeros(1), np.ones(1), np.ones(1), 0.01)


def make_dataset(tmp_path):
    path = tmp_path / "episode.h5"
    robot_names = [f"wheel_driving_joint{i}" for i in range(4)] + [f"joint{i}" for i in range(21)]
    with h5py.File(path, "w") as source:
        source.attrs.update(subtask_verified=True, dt_s=1 / 240)
        source["observations/step"] = np.arange(5) * 12 + 120
        source["commands/step"] = np.arange(48) + 120
        source["commands/phase"] = np.full(48, b"forbidden_teacher_phase")
        for body, names in (("robot", robot_names), ("left", ["a", "b"]), ("right", ["a", "b"])):
            source.attrs[body + "_joint_names"] = json.dumps(names)
            for group, count, suffix in (("observations", 5, ""), ("commands", 48, "_target")):
                source[f"{group}/{body}/joint_pos{suffix}"] = np.repeat(
                    np.arange(count, dtype=np.float32)[:, None], len(names), axis=1
                )
                velocity = np.zeros((count, len(names)), dtype=np.float32)
                if body == "robot":
                    velocity[:, :4] = 2
                source[f"{group}/{body}/joint_vel{suffix}"] = velocity
        for camera in ("shelf_a", "shelf_b"):
            source[f"observations/rgb/{camera}"] = np.zeros((5, 2, 3, 3), dtype=np.uint8)
        _, channels = motor_channels(source, "commands")
    manifest = tmp_path / "dataset.json"
    manifest.write_text(
        json.dumps(
            dict(
                channels=channels,
                episodes=[
                    dict(
                        path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), prompt="test instruction"
                    )
                ],
            )
        )
    )
    return manifest, path


def test_actions_start_at_observation_boundary_without_subsampling(tmp_path):
    manifest, _ = make_dataset(tmp_path)
    dataset = LibraryPi05Dataset(manifest, horizon=24)
    assert len(dataset) == 3
    sample = dataset[1]
    np.testing.assert_array_equal(sample["actions"][:, 4], np.arange(12, 36))
    assert sample["state"][4] == 1
    assert np.all(sample["actions"][:, :4] == 2)
    assert set(sample) == {"state", "actions", "image", "image_mask", "prompt"}
    assert not sample["image_mask"]["right_wrist_0_rgb"]
    assert len(LibraryPi05Dataset(manifest, horizon=48)) == 1


def test_modified_source_is_rejected(tmp_path):
    manifest, path = make_dataset(tmp_path)
    with h5py.File(path, "a") as source:
        source["commands/robot/joint_pos_target"][0, 4] = -99
    with pytest.raises(AssertionError, match="Episode changed"):
        LibraryPi05Dataset(manifest)


def test_unrepresented_velocity_command_is_rejected(tmp_path):
    _, path = make_dataset(tmp_path)
    with h5py.File(path, "a") as source:
        source["commands/right/joint_vel_target"][0, 0] = 1
        with pytest.raises(AssertionError, match="Nonzero velocity"):
            motor_channels(source, "commands")

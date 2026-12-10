# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check time alignment and applied-target preservation without launching Isaac Sim."""

import h5py
import numpy as np
from types import SimpleNamespace

import pytest

from isaaclab_arena_examples.library.vla.export_vla_episode import validate_alignment
from isaaclab_arena_examples.library.s1.s1_library_plan import catalog_for, full_plan
from isaaclab_arena_examples.library.vla.vla_recording import LibraryVLARecorder
from isaaclab_arena_examples.library.vla.vla_scenario import LibraryDemoScenario


class Array:
    """Provide the small proxy/tensor protocol used by the raw recorder."""

    def __init__(self, value):
        self.value = np.asarray(value, dtype=np.float32)
        self.torch = self

    def __getitem__(self, index):
        return Array(self.value[index])

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value

    def tolist(self):
        return self.value.tolist()


def body():
    """Return measured joints deliberately different from the applied motor targets."""
    return SimpleNamespace(
        joint_names=["joint"],
        data=SimpleNamespace(**{
            name: Array([value])
            for name, value in {
                "joint_pos": [0.25],
                "joint_vel": [0.5],
                "root_link_pose_w": [0, 0, 0, 0, 0, 0, 1],
                "joint_pos_target": [0.75],
                "joint_vel_target": [0.125],
            }.items()
        }),
    )


def recording(directory):
    """Write two complete observation intervals and an unobserved trailing command."""
    robot = body()
    writer = LibraryVLARecorder(directory, robot, {s: {"tool": body()} for s in ("left", "right")}, 0.01, 2, {})
    writer.observe(0)
    for step in range(5):
        writer.command(step, "settle" if step == 0 else "longer_phase_name")
        if (step + 1) % 2 == 0:
            writer.observe(step + 1)
    writer.close()
    return dict(times=np.asarray([0, 0.02, 0.04, 0.05]))


def test_commands_are_targets_and_do_not_alias_measurements(tmp_path):
    scene = recording(tmp_path)
    with h5py.File(tmp_path / "vla_raw.h5", "r") as raw:
        assert validate_alignment(raw, scene).tolist() == [0, 1, 2]
        assert np.all(raw["commands/robot/joint_pos_target"][:] == 0.75)
        assert np.all(raw["observations/robot/joint_pos"][:] == 0.25)
        assert raw["commands/phase"][1] == b"longer_phase_name"


@pytest.mark.parametrize("corruption", ["time", "command", "observation", "state", "failed"])
def test_incomplete_or_misaligned_data_is_rejected(tmp_path, corruption):
    scene = recording(tmp_path)
    with h5py.File(tmp_path / "vla_raw.h5", "r+") as raw:
        if corruption == "time":
            scene["times"][1] += 0.001
        elif corruption == "command":
            raw["commands/step"][2] = 99
        elif corruption == "observation":
            raw["observations/step"][1] = 3
        elif corruption == "state":
            raw["observations/robot/joint_pos"][0] = np.nan
        else:
            raw.attrs["status"] = "failed"
        with pytest.raises(AssertionError):
            validate_alignment(raw, scene)


@pytest.mark.parametrize("offset", [-0.014, 0, 0.014])
def test_teacher_goal_and_evaluation_source_stay_aligned(offset):
    scenario = LibraryDemoScenario(loan_row_offset_m=offset, appearance=1)
    catalog = catalog_for(1)
    plan = full_plan(1, True, 1.8, True)
    original_return_target = catalog["return_book"]["target"]
    scenario.apply_catalog(catalog)
    scenario.apply_plan(plan)
    reach = next(p for p in plan if p["name"] == "loan_reach")
    assert reach["xyz"] == catalog["loan_book"]["source"]
    assert catalog["return_book"]["target"] == original_return_target
    assert catalog_for(1)["loan_book"]["source"][1] == 1.59


@pytest.mark.parametrize("offset", [-0.014, 0.014])
def test_return_teacher_moves_with_return_and_blocker_catalog(offset):
    scenario = LibraryDemoScenario(return_row_offset_m=offset)
    catalog = catalog_for(1)
    plan = full_plan(1, True, 1.8, True)
    catalog["blocker"]["target"] = (1.35, -0.042, 0.97)
    scenario.apply_catalog(catalog)
    scenario.apply_plan(plan)
    reach = next(p for p in plan if p["name"] == "blocker_reach")
    seat = next(p for p in plan if p["name"] == "return_seat")
    assert reach["xyz"] == catalog["blocker"]["source"]
    assert seat["xyz"][:2] == catalog["return_book"]["target"][:2]
    assert next(p for p in plan if p["name"] == "return_reach")["xyz"][1] == -2.10


def test_camera_calibration_projects_forward_point_to_image_center():
    from isaaclab_arena_examples.library.vla.export_vla_episode import camera_calibration

    renderer = SimpleNamespace(view_rotation=Array(np.eye(3)), eye=Array([1, 2, 3]), height=480, width=640, focal=2.0)
    calibration = camera_calibration(renderer)
    camera = np.asarray(calibration["world_to_camera"]) @ [1, 2, 2, 1]
    pixel = np.asarray(calibration["intrinsics"]) @ camera[:3]
    assert camera[2] > 0
    assert np.allclose(pixel[:2] / pixel[2], [320, 240])


@pytest.mark.parametrize("corruption", [None, "contact", "slip", "floor", "unfinished", "support_dip"])
def test_segment_acceptance_keeps_full_workflow_separate(tmp_path, corruption):
    import json

    from isaaclab_arena_examples.library.vla.verify_vla_segment import verify

    report = dict(
        error=None,
        success=False,
        probe_high=True,
        stopped_after="loan_extract",
        trace=[dict(phase="loan_extract", tools=dict(right=dict(held="loan_book")))],
        scene=dict(
            book_size=[0.16, 0.035, 0.22],
            catalog=dict(loan_book=dict(source=[1.35, 1.59, 1.63], source_surface_z=1.52, min_lift_m=0.02)),
        ),
        final_book_poses=dict(loan_book=[1.145, 1.59, 1.70, 0, 0, 0, 1]),
        motion_audit=dict(
            books=dict(
                loan_book=dict(both_jaws_contact_fraction=1.0, max_relative_slip_m=0.001, min_held_bottom_m=1.52)
            )
        ),
    )
    verification = dict(
        unexpected_tool_contacts=[],
        target_floor_contacts=[],
        max_reported_tool_penetration_m=0.00001,
        max_working_neighbor_displacement_m=0.000001,
        criteria=dict(
            max_reported_tool_penetration_m=0.0005,
            max_unplanned_neighbor_displacement_m=0.005,
            min_bilateral_contact_fraction=0.8,
            max_book_slip_m=0.01,
            max_final_position_error_m=0.025,
        ),
    )
    if corruption == "contact":
        report["motion_audit"]["books"]["loan_book"]["both_jaws_contact_fraction"] = 0.2
    elif corruption == "slip":
        report["motion_audit"]["books"]["loan_book"]["max_relative_slip_m"] = 0.02
    elif corruption == "floor":
        verification["target_floor_contacts"] = [{}]
    elif corruption == "unfinished":
        report["stopped_after"] = "loan_raise"
    elif corruption == "support_dip":
        report["motion_audit"]["books"]["loan_book"]["min_held_bottom_m"] = 1.50
    (tmp_path / "result.json").write_text(json.dumps(report))
    (tmp_path / "verification.json").write_text(json.dumps(verification))
    result = verify(tmp_path, "extract_contact")
    assert result["success"] == (corruption is None)
    assert not result["full_workflow_success"]
    assert not result["evidence"]["fully_outside_shelf_depth"]


def test_motion_capture_uses_completed_step_time_and_applied_targets():
    from isaaclab_arena_examples.library.s1.s1_mobile_spatula import read_motion_record

    robot = body()
    robot.data.root_com_vel_w = Array([[0] * 6])
    book = body()
    book.data.root_link_pose_w = Array([[1.35, 1.59, 1.63, 0, 0, 0, 1]])
    book.data.root_com_vel_w = Array([[0] * 6])
    tool = body()
    tool.data.root_link_pose_w = Array([[1.15, 1.59, 1.63, 0, 0, 0, 1]])
    tool.data.joint_effort_limits = Array([[4]])
    sensor = SimpleNamespace(data=SimpleNamespace(force_matrix_w=Array([[[[0, 0, 1]]]])))
    tools = dict(
        right=dict(tool=tool, sensors=[sensor, sensor], held="loan_book", active="loan_book", arm_joint_ids=[0])
    )
    q = np.asarray([[0.75]])
    record = read_motion_record(
        robot,
        {"loan_book": book, "neighbor": book},
        tools,
        q,
        ["loan_book"],
        "loan_raise",
        12,
        1 / 240,
        {"neighbor": np.asarray([1.35, 1.59, 1.63, 0, 0, 0, 1])},
    )
    assert record["time_s"] == 0.05
    assert record["tools"]["right"]["arm_joint_targets"] == [0.75]
    assert record["tools"]["right"]["arm_joint_positions"] == [0.25]


def test_probe_phase_selection_does_not_modify_complete_plan():
    from isaaclab_arena_examples.library.s1.s1_mobile_spatula import select_run_phases

    plan = full_plan(1, True, 1.8, True)
    selected = select_run_phases(plan, SimpleNamespace(probe_shelf=False, probe_high=True, stop_after="loan_extract"))
    assert [phase["name"] for phase in selected] == [
        "settle",
        "loan_approach",
        "loan_reach",
        "grip_loan",
        "loan_raise",
        "loan_extract",
    ]
    assert plan[-1]["name"] == "done"


def test_obstructed_condition_moves_blocker_before_matching_target_reach():
    from isaaclab_arena_examples.library.s1.s1_mobile_spatula import select_run_phases

    scenario = LibraryDemoScenario(condition="clear_then_extract")
    catalog = catalog_for(1)
    plan = full_plan(1, False, 1.8, False)
    scenario.apply_catalog(catalog)
    scenario.apply_plan(plan)
    phases = select_run_phases(
        plan,
        SimpleNamespace(
            demo_condition="clear_then_extract", probe_shelf=True, probe_high=False, stop_after="loan_extract"
        ),
    )
    names = [phase["name"] for phase in phases]
    assert names.index("blocker_withdraw") < names.index("loan_reach")
    assert next(phase for phase in phases if phase["name"] == "loan_reach")["xyz"] == catalog["loan_book"]["source"]
    carrier = np.asarray(catalog["loan_book"]["source"]) - [0.24, 0, 0]
    obstacle = np.asarray(catalog["blocker"]["source"])
    assert np.all(abs(carrier - obstacle) < np.asarray([0.02, 0.065, 0.02]) + [0.08, 0.0175, 0.11])
    assert obstacle[0] > 1.16  # The front book's center remains over the shelf support.


def test_horizontal_condition_has_reachable_jaw_space_and_rotation_clearance():
    scenario = LibraryDemoScenario(condition="horizontal_clearance")
    catalog = catalog_for(1)
    plan = full_plan(1, False, 1.8, False)
    scenario.apply_catalog(catalog)
    scenario.apply_plan(plan)
    reach = next(phase for phase in plan if phase["name"] == "blocker_reach")
    lift = next(phase for phase in plan if phase["name"] == "blocker_raise")
    assert reach["xyz"] == catalog["blocker"]["source"]
    assert catalog["blocker"]["source_surface_z"] == 1.08
    assert 0.085 - 0.0175 > 0.04  # Supports leave room for the rotated 80 mm blade.
    assert lift["xyz"][2] - np.linalg.norm([0.11, 0.0175]) > 1.08 + 0.02
    assert catalog_for(1)["blocker"]["source"] == (1.35, 0, 0.97)


@pytest.mark.parametrize(
    "angle,condition,accepted",
    [
        (0, "baseline", False),
        (-10, "baseline", True),
        (-90, "horizontal_clearance", True),
        (-10, "horizontal_clearance", False),
    ],
)
def test_relocation_verifier_requires_the_claimed_initial_orientation(tmp_path, angle, condition, accepted):
    import json
    from scipy.spatial.transform import Rotation

    from isaaclab_arena_examples.library.vla.verify_vla_segment import verify

    report = dict(
        error=None,
        success=False,
        stopped_after="right_stow",
        trace=[dict(phase="right_stow")],
        scene=dict(demo_scenario=dict(condition=condition)),
    )
    verification = dict(
        unexpected_tool_contacts=[],
        target_floor_contacts=[],
        max_reported_tool_penetration_m=1e-6,
        max_working_neighbor_displacement_m=1e-6,
        books=dict(blocker=dict(success=True)),
        criteria=dict(max_reported_tool_penetration_m=0.0005, max_unplanned_neighbor_displacement_m=0.005),
    )
    (tmp_path / "result.json").write_text(json.dumps(report))
    (tmp_path / "verification.json").write_text(json.dumps(verification))
    pose = np.r_[[1.2, 0, 1.0985], Rotation.from_euler("x", angle, degrees=True).as_quat()]
    np.savez(tmp_path / "scene.npz", body_paths=np.asarray(["/World/Book_blocker"]), poses=pose.reshape(1, 1, 7))
    assert verify(tmp_path, "relocate_blocker")["success"] == accepted


def test_paired_direct_and_obstructed_cases_share_target_with_different_clearance_actions():
    from isaaclab_arena_examples.library.s1.s1_mobile_spatula import select_run_phases

    catalogs = []
    selected = []
    for condition in ("direct_extract", "clear_then_extract"):
        scenario = LibraryDemoScenario(condition=condition)
        catalog = catalog_for(1)
        plan = full_plan(1, False, 1.8, False)
        scenario.apply_catalog(catalog)
        scenario.apply_plan(plan)
        catalogs.append(catalog)
        selected.append(
            select_run_phases(
                plan,
                SimpleNamespace(
                    demo_condition=condition, probe_shelf=True, probe_high=False, stop_after="loan_extract"
                ),
            )
        )
    assert catalogs[0]["loan_book"] == catalogs[1]["loan_book"]
    assert catalogs[0]["blocker"]["source"] != catalogs[1]["blocker"]["source"]
    assert [p["name"] for p in selected[0]] == [
        "settle",
        "loan_approach",
        "loan_reach",
        "grip_loan",
        "loan_raise",
        "loan_extract",
    ]
    approach = next(p for p in selected[1] if p["name"] == "blocker_approach")
    assert approach["action"] is None
    assert approach["xyz"][2] - 0.04 > catalogs[1]["blocker"]["source"][2] + 0.11


def test_horizontal_seating_keeps_the_legacy_descent_speed_for_the_longer_drop():
    baseline = full_plan(1, False, 1.8, False)
    plan = full_plan(1, False, 1.8, False)
    LibraryDemoScenario(condition="horizontal_clearance").apply_plan(plan)
    seat = next(p for p in plan if p["name"] == "blocker_seat")
    original = next(p for p in baseline if p["name"] == "blocker_seat")
    assert np.isclose((1.24 - 0.972) / seat["duration"], (1.04 - 0.972) / original["duration"])


@pytest.mark.parametrize("position_error,angle_error,rejected", [(0.0005, 0, False), (0.004, 0, True), (0, 0.02, True)])
def test_row_entry_guard_uses_measured_tool_pose(position_error, angle_error, rejected):
    from scipy.spatial.transform import Rotation

    from isaaclab_arena_examples.library.s1.s1_mobile_control import validate_tool_alignment

    tool = body()
    tool.data.root_link_pose_w = Array([np.r_[[position_error, 0, 0], Rotation.from_euler("z", angle_error).as_quat()]])
    tools = dict(right=dict(tool=tool, goal=np.zeros(3), rotation=Rotation.identity()))
    phase = dict(name="loan_reach", side="right", require_aligned_tool=True)
    if rejected:
        with pytest.raises(AssertionError, match="Tool not aligned"):
            validate_tool_alignment(tools, phase)
    else:
        validate_tool_alignment(tools, phase)


def test_obstructed_case_waits_and_checks_alignment_before_target_entry():
    plan = full_plan(1, False, 1.8, False)
    LibraryDemoScenario(condition="clear_then_extract").apply_plan(plan)
    names = [p["name"] for p in plan]
    assert names.index("loan_align") == names.index("loan_approach") + 1
    assert names.index("loan_reach") == names.index("loan_align") + 1
    assert plan[names.index("loan_align")]["duration"] == 2.0
    assert plan[names.index("loan_reach")]["require_aligned_tool"]

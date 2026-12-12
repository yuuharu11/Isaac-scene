# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Verify measured policy-contact/classical-motion routes without rerunning physics."""

import argparse
import h5py
import hashlib
import json
import numpy as np
from pathlib import Path

from isaaclab_arena_examples.library.s1.analyze_mobile_spatula import analyze


def verify(directory, task):
    """Check route origin, policy interval, handback and the existing physical criteria.

    Args:
        directory: Completed or failed hybrid trial directory.
        task: Extract or return route starting at the original station.

    Returns:
        A task-scoped report; the original whole-library success flag stays unchanged.
    """
    directory = Path(directory)
    source = (directory / "result.json").read_bytes()
    run = json.loads(source)
    physical = analyze(directory, finalize=False)
    role = "grasp" if task == "extract" else "return"
    skill = next((s for s in run["contact_skills"] if s["role"] == role), None)
    with h5py.File(directory / "vla_raw.h5", "r") as recording:
        steps = recording["commands/step"][:]
        phases = recording["commands/phase"][:].astype(str)
    checks = dict(
        runtime_completed=run["error"] is None,
        starts_at_original_station=bool(
            np.linalg.norm(np.asarray(run["trace"][0]["base_pose"][:2]) - [-0.18, -2.31]) < 0.01
        ),
        no_shelf_initialization=not (run["probe_shelf"] or run["probe_high"]),
        policy_skill_confirmed=bool(skill and skill["success"] and skill["quiet_s"] >= 0.5),
        no_unexpected_tool_contacts=not physical["unexpected_tool_contacts"],
        no_floor_contacts=not physical["target_floor_contacts"],
        neighbors_within_existing_limit=physical["max_working_neighbor_displacement_m"]
        < physical["criteria"]["max_unplanned_neighbor_displacement_m"],
        penetration_within_existing_limit=physical["max_reported_tool_penetration_m"]
        < physical["criteria"]["max_reported_tool_penetration_m"],
    )
    if skill:
        mask = phases == "pi05_" + role
        checks["only_declared_policy_interval"] = bool(
            np.array_equal(steps[mask], np.arange(skill["entry_step"], skill["policy_end_step"]))
        )
        checks["no_policy_after_handback"] = not bool(
            np.any(np.char.startswith(phases[steps >= skill["policy_end_step"]], "pi05_"))
        )
        checks["classical_confirmation_recorded"] = "classical_" + role + "_confirmation" in phases
    if task == "extract":
        expected = [
            "travel_left_stow",
            "travel_right_stow",
            "drive_shelf_b_aisle",
            "drive_shelf_b",
            "raise_for_shelf_b",
            "loan_approach",
            "loan_reach",
            "pi05_grasp",
            "classical_grasp_confirmation",
            "loan_raise",
            "loan_extract",
            "exit_shelf_b",
            "loan_stow",
            "lower_for_travel",
            "drive_checkout",
            "checkout_seat",
            "release_loan",
            "checkout_clear",
        ]
        navigation = ["drive_shelf_b_aisle", "drive_shelf_b", "exit_shelf_b", "drive_checkout"]
        book = "loan_book"
        checks["no_teacher_grasp"] = "grip_loan" not in phases
    else:
        expected = [
            "grip_return",
            "drive_shelf_a_aisle",
            "drive_shelf_a",
            "return_align",
            "pi05_return",
            "classical_return_confirmation",
            "return_withdraw",
            "left_stow",
        ]
        navigation = ["drive_shelf_a_aisle", "drive_shelf_a"]
        book = "return_book"
        checks["no_teacher_return_contact"] = not any(
            n in phases for n in ["return_insert", "return_seat", "release_return"]
        )
    indices = [int(np.flatnonzero(phases == name)[0]) for name in expected if name in phases]
    checks["required_phases_in_order"] = len(indices) == len(expected) and indices == sorted(indices)
    events = {e["phase"]: e for e in run["navigation"]}
    checks["navigation_settled"] = all(
        n in events and events[n]["error_m"] < 0.006 and events[n]["quiet_s"] > 0.7 for n in navigation
    )
    checks["book_passed_existing_criteria"] = physical["books"][book]["success"]
    result = dict(
        scope=task + "_route",
        success=all(checks.values()),
        checks=checks,
        evidence=physical["books"][book],
        result_sha256=hashlib.sha256(source).hexdigest(),
        full_library_workflow_success=run["success"],
    )
    (directory / "route_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--task", choices=("extract", "return"), required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.directory, args.task), indent=2))

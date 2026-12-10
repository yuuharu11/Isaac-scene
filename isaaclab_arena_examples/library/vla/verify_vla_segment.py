# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Verify bounded shelf-contact subtasks separately from full library workflow success."""

import argparse
import hashlib
import json
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation


def verify(directory, task):
    """Evaluate one explicitly bounded subtask using the existing continuous physics audit.

    Args:
        directory: Recorded run with result.json and independent verification.json.
        task: return, extract_contact, relocate_blocker, or clear_then_extract.

    Returns:
        Checks, measured evidence and a subtask-only success flag.
    """
    source = (directory / "result.json").read_bytes()
    report = json.loads(source)
    verification = json.loads((directory / "verification.json").read_text())
    criteria = verification["criteria"]
    assert task in ("return", "extract_contact", "relocate_blocker", "clear_then_extract")
    checks = {
        "runtime_completed_without_error": report["error"] is None,
        "no_unexpected_tool_contacts": not verification["unexpected_tool_contacts"],
        "no_target_floor_contacts": not verification["target_floor_contacts"],
        "penetration_within_existing_limit": (
            verification["max_reported_tool_penetration_m"] < criteria["max_reported_tool_penetration_m"]
        ),
        "unplanned_neighbors_within_existing_limit": (
            verification["max_working_neighbor_displacement_m"] < criteria["max_unplanned_neighbor_displacement_m"]
        ),
    }
    evidence = {}
    if task == "return":
        checks["completed_return_withdraw"] = report["stopped_after"] == "return_withdraw"
        for name in ("return_book", "blocker"):
            checks[name + "_passed_existing_book_checks"] = verification["books"][name]["success"]
            evidence[name] = verification["books"][name]
        checks["planned_row_motion_passed"] = all(
            entry["success"] for entry in verification["planned_clearance_neighbors"].values()
        )
    elif task == "relocate_blocker":
        checks["completed_relocation"] = (
            report["stopped_after"] == "right_stow" and report["trace"][-1]["phase"] == "right_stow"
        )
        checks["blocker_passed_existing_checks"] = verification["books"]["blocker"]["success"]
        with np.load(directory / "scene.npz", allow_pickle=False) as scene:
            index = scene["body_paths"].tolist().index("/World/Book_blocker")
            initial = scene["poses"][0, index]
        initial_tilt = float(np.degrees(np.arccos(np.clip(Rotation.from_quat(initial[3:]).as_matrix()[2, 2], -1, 1))))
        checks["initial_book_was_not_upright"] = initial_tilt > 5
        if report["scene"].get("demo_scenario", {}).get("condition") == "horizontal_clearance":
            checks["initial_book_was_horizontal"] = 80 < initial_tilt < 100
        evidence.update(initial_tilt_deg=initial_tilt, blocker=verification["books"]["blocker"])
    else:
        checks["completed_contact_sequence"] = (
            (
                report["probe_high"]
                or (
                    report.get("probe_shelf", False)
                    and report["scene"].get("demo_scenario", {}).get("condition") == "direct_extract"
                )
                if task == "extract_contact"
                else report["probe_shelf"]
            )
            and report["stopped_after"] == "loan_extract"
            and report["trace"][-1]["phase"] == "loan_extract"
        )
        entry = report["scene"]["catalog"]["loan_book"]
        pose = np.asarray(report["final_book_poses"]["loan_book"])
        rotation = Rotation.from_quat(pose[3:]).as_matrix()
        half = np.asarray(report["scene"]["book_size"]) / 2
        bottom = float(pose[2] - np.abs(rotation[2]) @ half)
        audit = report["motion_audit"]["books"]["loan_book"]
        last = report["trace"][-1]
        checks.update(
            held_by_right_tool=last["tools"]["right"]["held"] == "loan_book",
            bilateral_contact=audit["both_jaws_contact_fraction"] > criteria["min_bilateral_contact_fraction"],
            slip_within_existing_limit=audit["max_relative_slip_m"] < criteria["max_book_slip_m"],
            lifted_above_source_support=bottom > entry["source_surface_z"] + entry["min_lift_m"],
            never_held_below_source_support=audit["min_held_bottom_m"] >= entry["source_surface_z"] - 0.005,
            pulled_forward_at_least_15cm=pose[0] < entry["source"][0] - 0.15,
            lateral_goal_error_within_existing_limit=abs(pose[1] - entry["source"][1])
            < criteria["max_final_position_error_m"],
            upright=rotation[2, 2] > np.cos(np.radians(15)),
        )
        evidence.update(
            max_relative_slip_m=audit["max_relative_slip_m"],
            both_jaws_contact_fraction=audit["both_jaws_contact_fraction"],
            lifted_bottom_m=bottom,
            fully_outside_shelf_depth=bool(pose[0] + np.abs(rotation[0]) @ half < 1.16),
        )
    if task == "clear_then_extract":
        catalog = report["scene"]["catalog"]
        carrier = np.asarray(catalog["loan_book"]["source"]) - [0.24, 0, 0]
        overlap = (
            np.asarray([0.02, 0.065, 0.02])
            + np.asarray(report["scene"]["book_size"]) / 2
            - abs(carrier - catalog["blocker"]["source"])
        )
        phases = list(dict.fromkeys(row["phase"] for row in report["trace"]))
        checks["direct_reach_initially_obstructed"] = bool((overlap > 0).all())
        checks["blocker_relocated_before_target_reach"] = (
            "blocker_withdraw" in phases
            and "loan_reach" in phases
            and phases.index("blocker_withdraw") < phases.index("loan_reach")
        )
        checks["blocker_passed_existing_checks"] = verification["books"]["blocker"]["success"]
        evidence["direct_reach_carrier_overlap_m"] = overlap.tolist()
        evidence["blocker"] = verification["books"]["blocker"]
    return dict(
        scope=task,
        success=all(checks.values()),
        full_workflow_success=bool(report["success"]),
        checks={key: bool(value) for key, value in checks.items()},
        evidence=evidence,
        result_sha256=hashlib.sha256(source).hexdigest(),
        note="Subtask acceptance only. extract_contact ends with the book held; deterministic base retreat follows.",
    )


def main():
    """Write a new subtask verification without modifying original workflow results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--task", required=True, choices=("return", "extract_contact", "relocate_blocker", "clear_then_extract")
    )
    args = parser.parse_args()
    result = verify(args.directory, args.task)
    with (args.directory / "segment_verification.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(dict(scope=result["scope"], success=result["success"], checks=result["checks"])))


if __name__ == "__main__":
    main()

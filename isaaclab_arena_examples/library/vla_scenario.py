# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Share bounded pilot variations between library geometry, teacher and evaluation."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class LibraryDemoScenario:
    """Describe pilot variations; this is separate from the larger collection candidate matrix."""

    loan_row_offset_m: float = 0.0
    """Lateral translation of the complete working loan row, within shelf-edge clearance."""

    return_row_offset_m: float = 0.0
    """Lateral translation of the working return row and its teacher goals."""

    condition: str = "baseline"
    """Optional contact task: baseline, direct_extract, clear_then_extract, or horizontal_clearance."""

    appearance: int = 0
    """Cyclic permutation of the existing four-color book palette."""

    def __post_init__(self):
        assert -0.014 <= self.loan_row_offset_m <= 0.014, "Pilot row offset must be within 14 mm."
        assert -0.014 <= self.return_row_offset_m <= 0.014, "Pilot return offset must be within 14 mm."
        assert self.condition in ("baseline", "direct_extract", "clear_then_extract", "horizontal_clearance")
        assert self.appearance in (0, 1), "Pilot appearance must be 0 or 1."

    def metadata(self):
        """Return the exact serializable pilot specification."""
        return asdict(self)

    def apply_catalog(self, catalog):
        """Translate shelf book positions in the newly created catalog in place.

        Args:
            catalog: Fresh mutable book catalog, shared by scene and evaluation.
        """
        if self.condition in ("clear_then_extract", "direct_extract"):
            catalog["blocker"]["source"] = (
                (1.20, 0, 0.97) if self.condition == "clear_then_extract" else (1.35, -0.15, 0.97)
            )
            catalog["loan_book"].update(source=(1.40, 0, 0.97), source_surface_z=0.86, slot="A-03")
        elif self.condition == "horizontal_clearance":
            catalog["blocker"].update(source=(1.20, 0, 1.0985), target=(1.20, -0.15, 0.97), source_surface_z=1.08)
        for name, entry in catalog.items():
            fields = ("source", "target") if name == "blocker" else ("target",) if name == "return_book" else ()
            for field in fields:
                x, y, z = entry[field]
                entry[field] = (x, y + self.return_row_offset_m, z)
            if name.startswith("loan_book"):
                x, y, z = entry["source"]
                entry["source"] = (x, y + self.loan_row_offset_m, z)

    def apply_plan(self, plan):
        """Translate shelf teacher goals in a fresh plan in place.

        Args:
            plan: Newly created single-book teacher plan.
        """
        if self.condition != "baseline":
            goals = {
                "blocker_approach": (1.15, 0, 1.18),
                "blocker_reach": (1.20, 0, 0.97),
                "blocker_raise": (1.20, 0, 1.04),
                "blocker_extract": (1.15, 0, 1.04),
            }
            if self.condition == "horizontal_clearance":
                goals.update(
                    blocker_approach=(1.00, 0, 1.0985),
                    blocker_reach=(1.20, 0, 1.0985),
                    blocker_raise=(1.20, 0, 1.24),
                    blocker_extract=(1.00, 0, 1.24),
                    blocker_shift=(1.15, -0.15, 1.24),
                    blocker_park=(1.20, -0.15, 1.24),
                    blocker_seat=(1.20, -0.15, 0.972),
                    blocker_withdraw=(1.05, -0.15, 1.12),
                )
            else:
                goals.update(
                    loan_approach=(1.20, 0, 0.97),
                    loan_reach=(1.40, 0, 0.97),
                    loan_raise=(1.40, 0, 1.04),
                    loan_extract=(1.15, 0, 1.04),
                )
            for phase in plan:
                if phase["name"] in goals:
                    phase["xyz"] = goals[phase["name"]]
                if self.condition in ("clear_then_extract", "direct_extract") and phase["name"] == "blocker_approach":
                    # Align above the front book before descending; a diagonal low approach pushes it sideways.
                    phase["action"] = None
                if self.condition == "horizontal_clearance" and phase["name"] == "blocker_seat":
                    # Match the verified legacy descent speed for the longer drop from the rotation clearance height.
                    phase["duration"] *= (1.24 - 0.972) / (1.04 - 0.972)
        if self.condition == "clear_then_extract":
            index = next(i for i, phase in enumerate(plan) if phase["name"] == "loan_approach")
            align = dict(plan[index], name="loan_align", duration=2.0, side=None, book=None, xyz=None, action=None)
            plan.insert(index + 1, align)
            next(phase for phase in plan if phase["name"] == "loan_reach")["require_aligned_tool"] = True
        return_section = False
        for phase in plan:
            if phase["name"] == "blocker_approach":
                return_section = True
            if return_section and phase["xyz"] is not None:
                x, y, z = phase["xyz"]
                phase["xyz"] = (x, y + self.return_row_offset_m, z)
            if phase["name"] == "left_stow":
                return_section = False
            if phase["name"] in ("loan_approach", "loan_reach", "loan_raise", "loan_extract"):
                x, y, z = phase["xyz"]
                phase["xyz"] = (x, y + self.loan_row_offset_m, z)

# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build a library room sized for Manmaru YOR: low three-level bookcases, a circulation counter and a reading corner.

The working bookcase stands against the rear wall with its top shelf at 0.80 m, which the YOR lift and the
reBot arms reach with the tool level. A book trolley beside it holds the book to shelve. The top row of the
working case leaves a gap narrower than that book; the books just right of the gap are dynamic so an arm can
push them aside. Two requested books stick out of their rows, as patrons often leave them: one on the top shelf
of bookcase C at the far end of the room and one on the bottom shelf of bookcase B. A third requested book stands
flush on the top shelf of bookcase B, for the BookFinger grippers: 1 cm of room on one side, and on the other only
5 mm (7 mm in the BookFinger layout) before two loose books. Books on the rows
holding a task book are fixed colliders and everything else is decoration.

The dense variant packs the shelving row tighter: a 12 mm gap, nine loose books and little free shelf beyond
them, so the gap must be held open while the book goes in. The BookFinger layout packs the trolley top shelf
around the trolley book (9 mm gaps) and leaves 7 mm on the high side of the flush book, room for the closed
BookFinger paddle.
"""

import numpy as np

BOOK_SIZE = (0.16, 0.035, 0.22)
"""Task book depth, thickness and height in metres."""
FLOOR_Z = -0.04
"""Top of the floor slab."""
SPINE_X = 1.27
"""Spines of shelved books are flush at this X; book centres sit half a depth behind it."""
CASE_FRONT_X = 1.255
"""Front edge of the bookcase boards and side panels."""
CASE_DEPTH = 0.32
LEVELS = (0.08, 0.44, 0.80)
"""Shelf surface heights of a low bookcase."""
CASE_TOP = 1.19
"""Top surface of a low bookcase."""
CASE_INNER = 1.0
"""Inner width of a bookcase."""
WORK_CASES = {"A": 0.0, "B": 1.06, "C": 2.12}
"""Centre Y of the low bookcases along the rear wall."""
SLOT_HALF_GAP = 0.052
"""Half of the free width around a book standing on the trolley."""
PACKED_SLOT_HALF_GAP = 0.0265
"""Half of the free width around the trolley book in the BookFinger layout: 9 mm on each side."""
TROLLEY_LOOSE_HEIGHTS = (0.22, 0.24, 0.21, 0.23, 0.20)
"""Heights of the loose trolley books on the +Y side of the trolley book in the dense variant, outwards."""
TROLLEY_LOOSE_ROOM = 0.03
"""Free trolley shelf beyond the loose trolley books, so they can slide."""
GAP_LOW = 0.030
"""Y of the fixed book face on the low side of the shelf gap in bookcase A."""
GAP_WIDTH = 0.040
"""Initial gap width: narrower than a book held between the finger pads (about 43 mm)."""
NEIGHBOUR_SIZE = (0.16, 0.030)
"""Depth and thickness of the loose books on the high side of the gap."""
NEIGHBOUR_HEIGHTS = (0.23, 0.21, 0.24)
"""Heights of the loose books, from the gap outwards."""
PUSH = 0.035
"""Distance the helper arm slides the loose books to widen the gap."""
LOOSE_ROOM = 0.075
"""Free shelf beyond the loose books, so they can slide."""
SHELVE_SLOT = (1.35, GAP_LOW + (GAP_WIDTH + PUSH) / 2, LEVELS[2] + BOOK_SIZE[2] / 2)
"""Centre of the widened gap in bookcase A where the book belongs."""
DENSE_GAP_WIDTH = 0.012
"""Initial gap in the dense variant: room for the closed BookFinger paddle, not for a book."""
DENSE_NEIGHBOUR_HEIGHTS = (0.23, 0.21, 0.24, 0.22, 0.20, 0.23, 0.25, 0.21, 0.22)
"""Heights of the loose books in the dense variant, from the gap outwards."""
DENSE_ROOM = 0.055
"""Free shelf beyond the loose books in the dense variant."""
DENSE_SLOT_WIDTH = 0.052
"""Free width between the fixed books and the helper blade that holds the loose books back in the dense variant."""
DENSE_SLOT = (1.35, GAP_LOW + DENSE_SLOT_WIDTH / 2, LEVELS[2] + BOOK_SIZE[2] / 2)
"""Centre of the held-open gap in the dense variant where the book belongs."""


def shelf_gap(dense=False):
    """Return the shelving gap layout: initial width, loose book heights, free shelf beyond them and the slot."""
    if dense:
        return DENSE_GAP_WIDTH, DENSE_NEIGHBOUR_HEIGHTS, DENSE_ROOM, DENSE_SLOT
    return GAP_WIDTH, NEIGHBOUR_HEIGHTS, LOOSE_ROOM, SHELVE_SLOT


TROLLEY = (0.95, -0.89, 0.75)
"""Book trolley centre (X, Y) and top shelf surface height, next to bookcase A."""
TROLLEY_BOOK = (TROLLEY[0] - 0.17 + BOOK_SIZE[0] / 2, TROLLEY[1], TROLLEY[2] + BOOK_SIZE[2] / 2)
"""Book to shelve, standing on the trolley top shelf with its spine towards the aisle."""
PROTRUDE = 0.06
"""How far the spine of a requested book sticks out past the flush spines of its row."""
FAR_BOOK = (SPINE_X - PROTRUDE + BOOK_SIZE[0] / 2, WORK_CASES["C"] + 0.18, LEVELS[2] + BOOK_SIZE[2] / 2)
"""Requested book on the top shelf of bookcase C, the farthest from the counter."""
LOW_BOOK = (SPINE_X - PROTRUDE + BOOK_SIZE[0] / 2, WORK_CASES["B"] - 0.12, LEVELS[0] + BOOK_SIZE[2] / 2)
"""Requested book on the bottom shelf of bookcase B."""
REQUEST_CLEARANCE = 0.003
"""Free space on each side of a requested book in its row."""
FLUSH_BOOK = (SPINE_X + BOOK_SIZE[0] / 2, WORK_CASES["B"] + 0.20, LEVELS[2] + BOOK_SIZE[2] / 2)
"""Requested book on the top shelf of bookcase B, flush with its row, for the BookFinger grippers."""
FLUSH_CLEARANCE = 0.010
"""Free space on the low (-Y) side of the flush book, where a BookFinger blade slides in."""
FLUSH_GAP = 0.005
"""Gap on the high side of the flush book in the default layout."""
BOOKFINGER_FLUSH_GAP = 0.007
"""Gap on the high side of the flush book in the BookFinger layout: room for the closed 5 mm BookFinger paddle,
too narrow for the open pair."""
FLUSH_NEIGHBOUR_HEIGHTS = (0.21, 0.23)
"""Heights of the loose books on the high side of the flush book, from the book outwards."""
FLUSH_ROOM = 0.05
"""Free shelf beyond the loose books next to the flush book, so they can slide."""


def flush_neighbour_centres(gap=FLUSH_GAP):
    """Return the centres of the loose books beside the flush book, from the book outwards.

    Args:
        gap: Gap between the flush book and the first loose book.
    """
    y = FLUSH_BOOK[1] + BOOK_SIZE[1] / 2 + gap
    centres = []
    for height in FLUSH_NEIGHBOUR_HEIGHTS:
        centres.append((SPINE_X + NEIGHBOUR_SIZE[0] / 2, y + NEIGHBOUR_SIZE[1] / 2, LEVELS[2] + height / 2))
        y += NEIGHBOUR_SIZE[1] + 0.001
    return centres


COUNTER_TOP = 0.86
RETURN_BOX = (0.85, -2.10)
CHECKOUT_BOX = (0.85, -1.55)
CHECKOUT_BOOK = (CHECKOUT_BOX[0], CHECKOUT_BOX[1], COUNTER_TOP + 0.002 + BOOK_SIZE[2] / 2)
"""Centre of a book standing on the floor of the checkout box."""
BOX_HALF = (0.18, 0.15)
"""Inner half extents (X, Y) of the counter boxes; their walls rise 6 cm above the counter."""

WOOD = (0.45, 0.30, 0.17)
DARK_WOOD = (0.30, 0.19, 0.11)
BOOK_PALETTE = [
    (0.14, 0.27, 0.45),
    (0.50, 0.17, 0.14),
    (0.22, 0.40, 0.27),
    (0.62, 0.48, 0.25),
    (0.35, 0.25, 0.45),
    (0.75, 0.70, 0.58),
    (0.16, 0.42, 0.47),
    (0.55, 0.30, 0.15),
    (0.40, 0.42, 0.45),
    (0.68, 0.26, 0.30),
]


class _LibraryBuilder:
    """Spawn the static library room for one simulation context."""

    def __init__(self, sim_utils, friction, rng):
        self._sim = sim_utils
        self._friction = friction
        self._rng = rng
        self.static_prims = 0
        """Number of static prims spawned so far."""

    def shape(self, name, cfg, xyz, color, collision=False, parent="/World/Library", roughness=0.75):
        cfg.visual_material = self._sim.PreviewSurfaceCfg(diffuse_color=color, roughness=roughness)
        if collision:
            cfg.collision_props = self._sim.CollisionPropertiesCfg(contact_offset=0.001, rest_offset=0.0)
            cfg.physics_material = self._friction
        cfg.func(f"{parent}/{name}", cfg, translation=tuple(float(v) for v in xyz))
        self.static_prims += 1

    def box(self, name, size, xyz, color, collision=False, parent="/World/Library"):
        """Spawn a static cuboid prim."""
        self.shape(name, self._sim.CuboidCfg(size=tuple(size)), xyz, color, collision, parent)

    def cylinder(self, name, radius, height, xyz, color, axis="Z"):
        """Spawn a static cylinder prim."""
        self.shape(name, self._sim.CylinderCfg(radius=radius, height=height, axis=axis), xyz, color)

    def sphere(self, name, radius, xyz, color):
        """Spawn a static sphere prim."""
        self.shape(name, self._sim.SphereCfg(radius=radius), xyz, color)

    def book_row(self, prefix, cy, surface, half_width, keep_clear=(), collision=False, x_spine=SPINE_X, facing=1):
        """Fill a shelf row with upright books, leaving (low, high) Y intervals free."""
        rng = self._rng
        y = cy - half_width + 0.004
        index = 0
        while True:
            width = float(rng.choice([0.026, 0.030, 0.034, 0.038, 0.045]))
            height = float(rng.uniform(0.19, 0.25))
            depth = float(rng.uniform(0.15, 0.18))
            blocked = next(((lo, hi) for lo, hi in keep_clear if y < hi and y + width > lo), None)
            if blocked:
                y = blocked[1]
                continue
            if y + width > cy + half_width - 0.004:
                break
            color = BOOK_PALETTE[int(rng.integers(len(BOOK_PALETTE)))]
            x = x_spine + facing * depth / 2
            self.box(
                f"{prefix}Book{index}",
                (depth, width, height),
                (x, y + width / 2, surface + height / 2),
                color,
                collision,
            )
            if rng.random() < 0.45:
                # Call-number label on the spine.
                self.box(
                    f"{prefix}Label{index}",
                    (0.002, width * 0.7, 0.035),
                    (x_spine - facing * 0.001, y + width / 2, surface + 0.045),
                    (0.95, 0.94, 0.88),
                )
            y += width + float(rng.uniform(0.001, 0.006))
            index += 1
        return index

    def low_bookcase(self, prefix, cy, x_front=CASE_FRONT_X, facing=1, keep_clear=None, working=False):
        """Spawn a three-level bookcase whose open front faces -X (facing=1) or +X (facing=-1).

        A working case collides; on it, only the rows listed in keep_clear get colliding books.
        """
        cx = x_front + facing * CASE_DEPTH / 2
        back_x = x_front + facing * (CASE_DEPTH + 0.0125)
        self.box(
            prefix + "Back",
            (0.025, CASE_INNER + 0.05, CASE_TOP - FLOOR_Z),
            (back_x, cy, (CASE_TOP + FLOOR_Z) / 2),
            DARK_WOOD,
            working,
        )
        for side in (-1, 1):
            self.box(
                prefix + f"Side{side + 1}",
                (CASE_DEPTH, 0.025, CASE_TOP - FLOOR_Z),
                (cx, cy + side * (CASE_INNER / 2 + 0.0125), (CASE_TOP + FLOOR_Z) / 2),
                WOOD,
                working,
            )
        self.box(
            prefix + "Plinth",
            (0.02, CASE_INNER, LEVELS[0] - FLOOR_Z - 0.03),
            (x_front + facing * 0.01, cy, (LEVELS[0] - 0.03 + FLOOR_Z) / 2),
            DARK_WOOD,
        )
        books = 0
        for level, surface in enumerate(LEVELS):
            self.box(prefix + f"Board{level}", (CASE_DEPTH, CASE_INNER, 0.03), (cx, cy, surface - 0.015), WOOD, working)
            clear = (keep_clear or {}).get(level, ())
            books += self.book_row(
                f"{prefix}Row{level}",
                cy,
                surface,
                CASE_INNER / 2,
                clear,
                collision=working and level in (keep_clear or {}),
                x_spine=x_front + facing * 0.015,
                facing=facing,
            )
        self.box(
            prefix + "Top", (CASE_DEPTH + 0.02, CASE_INNER + 0.07, 0.03), (cx, cy, CASE_TOP - 0.015), WOOD, working
        )
        return books

    def build_shell(self):
        """Spawn the room shell: warm wooden floor, cream walls and an aisle carpet."""
        self.box("Floor", (6.2, 7.6, 0.10), (-0.4, -0.3, FLOOR_Z - 0.05), (0.58, 0.44, 0.30), True)
        for i in range(13):
            self.box(f"FloorSeam{i}", (6.2, 0.006, 0.001), (-0.4, -3.9 + i * 0.6, FLOOR_Z + 0.0005), (0.47, 0.34, 0.22))
        self.box("Carpet", (1.6, 5.6, 0.002), (0.25, -0.45, FLOOR_Z + 0.001), (0.24, 0.38, 0.40))
        for side in (-1, 1):
            self.box(
                f"CarpetBorder{side + 1}",
                (0.03, 5.6, 0.003),
                (0.25 + side * 0.785, -0.45, FLOOR_Z + 0.0015),
                (0.72, 0.62, 0.42),
            )
        self.box("RearWall", (0.08, 7.6, 2.8), (2.1, -0.3, 1.36), (0.90, 0.87, 0.78))
        self.box("SideWall", (3.6, 0.08, 2.8), (0.30, 3.30, 1.36), (0.86, 0.84, 0.76))
        self.box("RearSkirting", (0.02, 7.6, 0.10), (2.05, -0.3, FLOOR_Z + 0.05), DARK_WOOD)
        self.box("SideSkirting", (3.6, 0.02, 0.10), (0.30, 3.25, FLOOR_Z + 0.05), DARK_WOOD)

    def build_working_cases(self, dense=False, flush_gap=FLUSH_GAP):
        """Spawn the low working bookcases with category signs, and return the shelved book count.

        Args:
            dense: Use the dense shelving row.
            flush_gap: Gap on the high side of the flush book.
        """
        shelved = 0
        gap_width, heights, room, slot = shelf_gap(dense)
        loose_end = GAP_LOW + gap_width + len(heights) * (NEIGHBOUR_SIZE[1] + 0.001) + room

        def around(book, clearance=REQUEST_CLEARANCE):
            half = BOOK_SIZE[1] / 2 + clearance
            return ((book[1] - half, book[1] + half),)

        flush_end = flush_neighbour_centres(flush_gap)[-1][1] + NEIGHBOUR_SIZE[1] / 2 + FLUSH_ROOM
        keep = {
            "A": {2: ((GAP_LOW - 0.066, loose_end),)},
            "B": {0: around(LOW_BOOK), 2: ((FLUSH_BOOK[1] - BOOK_SIZE[1] / 2 - FLUSH_CLEARANCE, flush_end),)},
            "C": {2: around(FAR_BOOK)},
        }
        sign_colors = {"A": (0.20, 0.42, 0.62), "B": (0.62, 0.32, 0.18), "C": (0.28, 0.50, 0.30)}
        for letter, cy in WORK_CASES.items():
            shelved += self.low_bookcase(f"Case{letter}", cy, keep_clear=keep.get(letter), working=letter in keep)
            self.box(
                f"Case{letter}Sign",
                (0.02, 0.32, 0.12),
                (CASE_FRONT_X + 0.16, cy, CASE_TOP + 0.075),
                sign_colors[letter],
            )
            self.box(
                f"Case{letter}SignBand",
                (0.002, 0.24, 0.03),
                (CASE_FRONT_X + 0.149, cy, CASE_TOP + 0.075),
                (0.96, 0.95, 0.90),
            )
        shelved += self.low_bookcase("CaseD", -3.05)
        # Two fixed books end flush on the low side of the gap.
        for i, (height, color) in enumerate(((0.22, BOOK_PALETTE[0]), (0.24, BOOK_PALETTE[4]))):
            y = GAP_LOW - 0.0305 * (i + 0.5) - 0.0005 * i
            self.box(
                f"GapFixedBook{i}", (0.16, 0.030, height), (SPINE_X + 0.08, y, LEVELS[2] + height / 2), color, True
            )
        self.box(
            "ShelveSlotMarker",
            (0.004, 0.08, 0.006),
            (CASE_FRONT_X - 0.002, slot[1], LEVELS[2] - 0.02),
            (0.95, 0.80, 0.20),
        )
        return shelved

    def build_windows_and_clock(self):
        """Spawn the rear and side windows and the wall clock."""
        for i, y in enumerate((-2.9, -1.0, 0.53, 2.12)):
            self.box(f"RearWindowFrame{i}", (0.03, 1.0, 0.86), (2.055, y, 1.86), WOOD)
            self.box(f"RearWindowGlass{i}", (0.012, 0.92, 0.78), (2.04, y, 1.86), (0.66, 0.80, 0.86))
            self.box(f"RearWindowMullion{i}", (0.014, 0.025, 0.78), (2.034, y, 1.86), (0.90, 0.88, 0.80))
        for i, x in enumerate((-1.75, -0.35)):
            self.box(f"SideWindowFrame{i}", (1.0, 0.03, 1.0), (x, 3.255, 1.75), WOOD)
            self.box(f"SideWindowGlass{i}", (0.92, 0.012, 0.92), (x, 3.24, 1.75), (0.66, 0.80, 0.86))
            self.box(f"SideWindowMullion{i}", (0.025, 0.014, 0.92), (x, 3.233, 1.75), (0.90, 0.88, 0.80))
        self.cylinder("ClockFace", 0.16, 0.03, (2.045, -1.83, 1.95), (0.96, 0.95, 0.90), axis="X")
        self.cylinder("ClockRim", 0.175, 0.02, (2.055, -1.83, 1.95), DARK_WOOD, axis="X")
        self.box("ClockHandHour", (0.004, 0.012, 0.09), (2.026, -1.83, 1.985), (0.1, 0.1, 0.1))
        self.box("ClockHandMinute", (0.004, 0.12, 0.010), (2.024, -1.79, 1.95), (0.1, 0.1, 0.1))

    def build_counter(self):
        """Spawn the circulation counter with the return and checkout boxes."""
        counter_y, counter_len = -1.83, 1.36
        self.box("CounterTop", (0.48, counter_len, 0.04), (0.85, counter_y, COUNTER_TOP - 0.02), WOOD, True)
        self.box(
            "CounterBody",
            (0.40, counter_len - 0.06, COUNTER_TOP - 0.04 - FLOOR_Z),
            (0.89, counter_y, (COUNTER_TOP - 0.04 + FLOOR_Z) / 2),
            (0.80, 0.74, 0.62),
            True,
        )
        self.box("CounterFrontBand", (0.004, counter_len - 0.06, 0.10), (0.688, counter_y, 0.62), DARK_WOOD)
        self.box("CounterKick", (0.004, counter_len - 0.06, 0.08), (0.688, counter_y, FLOOR_Z + 0.04), DARK_WOOD)
        box_colors = {"Return": (0.70, 0.40, 0.16), "Checkout": (0.14, 0.45, 0.55)}
        for name, (bx, by) in (("Return", RETURN_BOX), ("Checkout", CHECKOUT_BOX)):
            color = box_colors[name]
            for side in (-1, 1):
                self.box(
                    f"{name}BoxSide{side + 1}",
                    (2 * BOX_HALF[0], 0.012, 0.06),
                    (bx, by + side * BOX_HALF[1], COUNTER_TOP + 0.03),
                    color,
                    True,
                )
                self.box(
                    f"{name}BoxEnd{side + 1}",
                    (0.012, 2 * BOX_HALF[1], 0.06),
                    (bx + side * BOX_HALF[0], by, COUNTER_TOP + 0.03),
                    color,
                    True,
                )
            self.box(
                f"{name}BoxFloor",
                (2 * BOX_HALF[0], 2 * BOX_HALF[1], 0.002),
                (bx, by, COUNTER_TOP + 0.001),
                tuple(0.8 * c for c in color),
            )
            # Standing sign at the back of each box.
            self.box(f"{name}Sign", (0.012, 0.20, 0.13), (1.06, by, COUNTER_TOP + 0.075), color)
            self.box(f"{name}SignBand", (0.002, 0.15, 0.03), (1.053, by, COUNTER_TOP + 0.075), (0.96, 0.95, 0.90))
        self.box("MonitorStand", (0.06, 0.06, 0.12), (1.0, -2.40, COUNTER_TOP + 0.06), (0.15, 0.15, 0.16))
        self.box("MonitorScreen", (0.02, 0.15, 0.11), (0.99, -2.40, COUNTER_TOP + 0.17), (0.08, 0.09, 0.10))
        self.box("Keyboard", (0.12, 0.05, 0.012), (0.86, -2.40, COUNTER_TOP + 0.006), (0.20, 0.20, 0.22))
        self.box("Scanner", (0.06, 0.05, 0.04), (0.98, -1.23, COUNTER_TOP + 0.02), (0.18, 0.19, 0.20))

    def book_trolley(self, prefix, tx, ty, length, levels, keep_clear=()):
        """Spawn a two-tier book trolley with books facing -X; only the top shelf collides."""
        for level, z in enumerate(levels):
            top = level == len(levels) - 1
            self.box(f"{prefix}Shelf{level}", (0.36, length, 0.02), (tx, ty, z - 0.01), (0.55, 0.57, 0.60), top)
            self.book_row(f"{prefix}Row{level}", ty, z, length / 2 - 0.02, keep_clear if top else (), x_spine=tx - 0.17)
        post = levels[-1] + 0.10 - FLOOR_Z
        for sx in (-1, 1):
            for sy in (-1, 1):
                self.box(
                    f"{prefix}Post{sx + 1}{sy + 1}",
                    (0.025, 0.025, post),
                    (tx + sx * 0.17, ty + sy * (length / 2 - 0.01), FLOOR_Z + post / 2),
                    (0.45, 0.47, 0.50),
                )
                self.cylinder(
                    f"{prefix}Wheel{sx + 1}{sy + 1}",
                    0.03,
                    0.02,
                    (tx + sx * 0.17, ty + sy * (length / 2 - 0.01), FLOOR_Z + 0.03),
                    (0.1, 0.1, 0.1),
                    axis="X",
                )
        self.box(f"{prefix}Handle", (0.025, length, 0.025), (tx + 0.17, ty, levels[-1] + 0.10), (0.45, 0.47, 0.50))

    def build_trolleys(self, slot_half_gap=SLOT_HALF_GAP, loose=False):
        """Spawn the task trolley beside bookcase A and a spare one by the counter.

        Args:
            slot_half_gap: Half of the free width around the trolley book.
            loose: Leave room for the loose trolley books beside the trolley book.
        """
        high = TROLLEY_BOOK[1] + slot_half_gap
        if loose:
            high += len(TROLLEY_LOOSE_HEIGHTS) * (NEIGHBOUR_SIZE[1] + 0.001) + TROLLEY_LOOSE_ROOM
        self.book_trolley(
            "Trolley", TROLLEY[0], TROLLEY[1], 0.48, (0.32, TROLLEY[2]), ((TROLLEY_BOOK[1] - slot_half_gap, high),)
        )
        self.book_trolley("SpareTrolley", 0.20, -3.05, 0.80, (0.20, 0.55))

    def build_reading_corner(self):
        """Spawn the reading corner, the window-seat shelf and the plants."""
        for t, (x, y) in enumerate(((-1.75, 2.55), (-0.35, 2.55))):
            self.box(f"ReadingTable{t}", (1.10, 0.62, 0.04), (x, y, 0.72), WOOD)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    self.box(
                        f"ReadingLeg{t}{sx + 1}{sy + 1}",
                        (0.04, 0.04, 0.72),
                        (x + sx * 0.50, y + sy * 0.26, (0.70 + FLOOR_Z) / 2),
                        DARK_WOOD,
                    )
            for c, (cx, cy) in enumerate(((x - 0.28, y - 0.48), (x + 0.28, y - 0.48))):
                self.box(f"Chair{t}{c}Seat", (0.42, 0.40, 0.04), (cx, cy, 0.44), (0.32, 0.45, 0.40))
                self.box(f"Chair{t}{c}Back", (0.42, 0.04, 0.42), (cx, cy - 0.19, 0.67), (0.32, 0.45, 0.40))
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        self.box(
                            f"Chair{t}{c}Leg{sx + 1}{sy + 1}",
                            (0.03, 0.03, 0.46),
                            (cx + sx * 0.18, cy + sy * 0.17, (0.42 + FLOOR_Z) / 2),
                            DARK_WOOD,
                        )
            self.cylinder(f"Lamp{t}Base", 0.07, 0.02, (x + 0.35, y + 0.12, 0.75), (0.20, 0.30, 0.22))
            self.cylinder(f"Lamp{t}Stem", 0.012, 0.30, (x + 0.35, y + 0.12, 0.90), (0.75, 0.66, 0.40))
            self.cylinder(f"Lamp{t}Shade", 0.10, 0.10, (x + 0.35, y + 0.12, 1.06), (0.22, 0.42, 0.30))
            for b in range(3):
                self.box(
                    f"Table{t}Book{b}",
                    (0.22, 0.16, 0.025),
                    (x - 0.15 + 0.02 * b, y + 0.05, 0.755 + 0.026 * b),
                    BOOK_PALETTE[(3 * t + b) % len(BOOK_PALETTE)],
                )
        # Low window-seat shelf under the side windows.
        self.box("WindowShelf", (2.80, 0.30, 0.55), (-1.05, 3.10, (0.51 + FLOOR_Z) / 2), WOOD)
        for b, x in enumerate(np.arange(-2.3, 0.2, 0.32)):
            self.box(
                f"WindowShelfBook{b}", (0.03, 0.17, 0.22), (x, 3.08, 0.51 + 0.11), BOOK_PALETTE[b % len(BOOK_PALETTE)]
            )
        # Plants frame the reading corner and the counter.
        for p, (x, y) in enumerate(((0.75, 2.95), (0.20, -3.70), (-2.55, 2.95))):
            self.cylinder(f"Plant{p}Pot", 0.16, 0.36, (x, y, FLOOR_Z + 0.18), (0.62, 0.36, 0.24))
            self.sphere(f"Plant{p}Leaves", 0.30, (x, y, 0.62), (0.22, 0.45, 0.22))
            self.sphere(f"Plant{p}LeavesTop", 0.20, (x + 0.05, y - 0.04, 0.88), (0.26, 0.52, 0.25))

    def dynamic_book(self, books, RigidObject, RigidObjectCfg, name, size, xyz, color, mass):
        """Spawn a rigid book with covers, spine and a call-number tag facing -X."""
        depth, width, height = size
        path = "/World/Book_" + name
        cfg = self._sim.CuboidCfg(
            size=size,
            rigid_props=self._sim.RigidBodyPropertiesCfg(
                solver_position_iteration_count=32, solver_velocity_iteration_count=8
            ),
            collision_props=self._sim.CollisionPropertiesCfg(contact_offset=0.001, rest_offset=0.0),
            mass_props=self._sim.MassPropertiesCfg(mass=mass),
            physics_material=self._friction,
            visual_material=self._sim.PreviewSurfaceCfg(diffuse_color=(0.92, 0.89, 0.80)),
        )
        books[name] = RigidObject(
            RigidObjectCfg(
                prim_path=path,
                spawn=cfg,
                init_state=RigidObjectCfg.InitialStateCfg(pos=(xyz[0], xyz[1], xyz[2] + 0.001)),
            )
        )
        # Covers and spine stand 0.5 mm proud of the page block on every shared face, so no two visible
        # faces are coplanar and the renderer cannot flicker between the cover and page colours.
        for side in (-1, 1):
            self.box(
                f"Cover{side + 1}",
                (depth + 0.001, 0.002, height + 0.001),
                (0.0005, side * (width / 2 - 0.0005), 0),
                color,
                parent=path,
            )
        self.box("Spine", (0.003, width + 0.002, height + 0.001), (-depth / 2 + 0.001, 0, 0), color, parent=path)
        self.box(
            "Tag", (0.001, width * 0.77, 0.050), (-depth / 2 - 0.0004, 0, height / 4), (0.98, 0.98, 0.95), parent=path
        )


def create_manmaru_library(sim, dense=False, bookfinger=False):
    """Spawn the room and return the dynamic task books and scene metadata.

    Args:
        sim: Simulation context before reset.
        dense: Use the dense shelving row, with nine loose books ("neighbour0".."neighbour8"), and loose trolley
            books ("trolley_neighbour0".."trolley_neighbour4") beside the trolley book.
        bookfinger: Use the BookFinger layout: a packed trolley shelf and a 7 mm gap beside the flush book.

    Returns:
        Mapping of "trolley_book", "neighbour0".."neighbour2", "far_book", "low_book", "flush_book" and
        "flush_neighbour0".."flush_neighbour1" to rigid objects, and scene metadata.
    """
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObject, RigidObjectCfg

    friction = sim_utils.RigidBodyMaterialCfg(static_friction=0.5, dynamic_friction=0.4, restitution=0.0)
    build = _LibraryBuilder(sim_utils, friction, np.random.default_rng(7))
    build.build_shell()
    flush_gap = BOOKFINGER_FLUSH_GAP if bookfinger else FLUSH_GAP
    shelved = build.build_working_cases(dense, flush_gap)
    build.build_windows_and_clock()
    build.build_counter()
    build.build_trolleys(PACKED_SLOT_HALF_GAP if bookfinger else SLOT_HALF_GAP, loose=dense)
    build.build_reading_corner()
    books = {}
    build.dynamic_book(
        books, RigidObject, RigidObjectCfg, "trolley_book", BOOK_SIZE, TROLLEY_BOOK, (0.66, 0.10, 0.08), 0.18
    )
    for name, xyz, color in (
        ("far_book", FAR_BOOK, (0.16, 0.36, 0.62)),
        ("low_book", LOW_BOOK, (0.20, 0.52, 0.30)),
        ("flush_book", FLUSH_BOOK, (0.82, 0.50, 0.12)),
    ):
        build.dynamic_book(books, RigidObject, RigidObjectCfg, name, BOOK_SIZE, xyz, color, 0.18)
    gap_width, heights, _, slot = shelf_gap(dense)
    y = GAP_LOW + gap_width
    for i, height in enumerate(heights):
        size = (NEIGHBOUR_SIZE[0], NEIGHBOUR_SIZE[1], height)
        build.dynamic_book(
            books,
            RigidObject,
            RigidObjectCfg,
            f"neighbour{i}",
            size,
            (SPINE_X + size[0] / 2, y + size[1] / 2, LEVELS[2] + height / 2),
            BOOK_PALETTE[(2 * i + 1) % len(BOOK_PALETTE)],
            0.15,
        )
        y += size[1] + 0.001
    y = TROLLEY_BOOK[1] + PACKED_SLOT_HALF_GAP
    for i, height in enumerate(TROLLEY_LOOSE_HEIGHTS if dense else ()):
        size = (NEIGHBOUR_SIZE[0], NEIGHBOUR_SIZE[1], height)
        build.dynamic_book(
            books,
            RigidObject,
            RigidObjectCfg,
            f"trolley_neighbour{i}",
            size,
            (TROLLEY_BOOK[0], y + size[1] / 2, TROLLEY[2] + height / 2),
            BOOK_PALETTE[(2 * i + 3) % len(BOOK_PALETTE)],
            0.15,
        )
        y += size[1] + 0.001
    for i, (xyz, height) in enumerate(zip(flush_neighbour_centres(flush_gap), FLUSH_NEIGHBOUR_HEIGHTS)):
        build.dynamic_book(
            books,
            RigidObject,
            RigidObjectCfg,
            f"flush_neighbour{i}",
            (NEIGHBOUR_SIZE[0], NEIGHBOUR_SIZE[1], height),
            xyz,
            BOOK_PALETTE[(2 * i + 4) % len(BOOK_PALETTE)],
            0.15,
        )
    return books, {
        "room": "Manmaru library: low bookcases, book trolley, circulation counter, reading corner",
        "case_top_m": CASE_TOP,
        "working_level_m": LEVELS[2],
        "trolley_book": TROLLEY_BOOK,
        "shelve_slot": slot,
        "far_book": FAR_BOOK,
        "low_book": LOW_BOOK,
        "flush_book": FLUSH_BOOK,
        "checkout_book": CHECKOUT_BOOK,
        "gap_initial_m": gap_width,
        "gap_after_push_m": DENSE_SLOT_WIDTH if dense else GAP_WIDTH + PUSH,
        "shelved_static_books": shelved,
        "static_prims": build.static_prims,
        "floor_z": FLOOR_Z,
    }

# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build a library room sized for Manmaru YOR: low three-level bookcases, a circulation counter and a reading corner.

The working bookcases stand against the rear wall with their top shelf at 0.80 m, which the YOR lift and the
reBot arms reach with the tool level. Books on the working rows are fixed colliders; the two task books are
dynamic. Everything outside the robot's aisle is decoration.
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
"""Half of the free width around an empty slot or the book to fetch."""
SHELVE_SLOT = (1.35, 0.05, LEVELS[2] + BOOK_SIZE[2] / 2)
"""Empty top-row slot in bookcase A where the returned book belongs."""
FETCH_BOOK = (1.35, 1.00, LEVELS[2] + BOOK_SIZE[2] / 2)
"""Requested book on the top row of bookcase B."""
COUNTER_TOP = 0.86
RETURN_BOX_BOOK = (0.85, -2.10, COUNTER_TOP + BOOK_SIZE[2] / 2)
"""Returned book standing in the return box on the counter."""
CHECKOUT_BOOK = (0.85, -1.55, COUNTER_TOP + BOOK_SIZE[2] / 2)
"""Checkout box slot on the counter."""
BOX_HALF = (0.18, 0.15)
"""Inner half extents (X, Y) of the counter boxes; their walls rise 6 cm above the counter."""

WOOD = (0.45, 0.30, 0.17)
DARK_WOOD = (0.30, 0.19, 0.11)
BOOK_PALETTE = [
    (0.14, 0.27, 0.45), (0.50, 0.17, 0.14), (0.22, 0.40, 0.27), (0.62, 0.48, 0.25), (0.35, 0.25, 0.45),
    (0.75, 0.70, 0.58), (0.16, 0.42, 0.47), (0.55, 0.30, 0.15), (0.40, 0.42, 0.45), (0.68, 0.26, 0.30),
]


def create_manmaru_library(sim):
    """Spawn the room and return the dynamic task books and scene metadata.

    Args:
        sim: Simulation context before reset.

    Returns:
        Mapping of "return_book" and "fetch_book" to rigid objects, and scene metadata.
    """
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObject, RigidObjectCfg

    friction = sim_utils.RigidBodyMaterialCfg(static_friction=0.5, dynamic_friction=0.4, restitution=0.0)
    count = {"static": 0}

    def shape(name, cfg, xyz, color, collision=False, parent="/World/Library", roughness=0.75):
        cfg.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=roughness)
        if collision:
            cfg.collision_props = sim_utils.CollisionPropertiesCfg(contact_offset=0.001, rest_offset=0.0)
            cfg.physics_material = friction
        cfg.func(f"{parent}/{name}", cfg, translation=tuple(float(v) for v in xyz))
        count["static"] += 1

    def box(name, size, xyz, color, collision=False, parent="/World/Library"):
        shape(name, sim_utils.CuboidCfg(size=tuple(size)), xyz, color, collision, parent)

    def cylinder(name, radius, height, xyz, color, axis="Z"):
        shape(name, sim_utils.CylinderCfg(radius=radius, height=height, axis=axis), xyz, color)

    def sphere(name, radius, xyz, color):
        shape(name, sim_utils.SphereCfg(radius=radius), xyz, color)

    rng = np.random.default_rng(7)

    def book_row(prefix, cy, surface, half_width, keep_clear=(), collision=False, x_spine=SPINE_X, facing=1):
        """Fill a shelf row with upright books, leaving (low, high) Y intervals free."""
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
            box(f"{prefix}Book{index}", (depth, width, height), (x, y + width / 2, surface + height / 2), color, collision)
            if rng.random() < 0.45:
                # Call-number label on the spine.
                box(f"{prefix}Label{index}", (0.002, width * 0.7, 0.035),
                    (x_spine - facing * 0.001, y + width / 2, surface + 0.045), (0.95, 0.94, 0.88))
            y += width + float(rng.uniform(0.001, 0.006))
            index += 1
        return index

    def low_bookcase(prefix, cy, x_front=CASE_FRONT_X, facing=1, keep_clear=None, working=False):
        """Three-level bookcase whose open front faces -X (facing=1) or +X (facing=-1)."""
        cx = x_front + facing * CASE_DEPTH / 2
        back_x = x_front + facing * (CASE_DEPTH + 0.0125)
        box(prefix + "Back", (0.025, CASE_INNER + 0.05, CASE_TOP - FLOOR_Z), (back_x, cy, (CASE_TOP + FLOOR_Z) / 2),
            DARK_WOOD, working)
        for side in (-1, 1):
            box(prefix + f"Side{side + 1}", (CASE_DEPTH, 0.025, CASE_TOP - FLOOR_Z),
                (cx, cy + side * (CASE_INNER / 2 + 0.0125), (CASE_TOP + FLOOR_Z) / 2), WOOD, working)
        box(prefix + "Plinth", (0.02, CASE_INNER, LEVELS[0] - FLOOR_Z - 0.03),
            (x_front + facing * 0.01, cy, (LEVELS[0] - 0.03 + FLOOR_Z) / 2), DARK_WOOD)
        books = 0
        for level, surface in enumerate(LEVELS):
            box(prefix + f"Board{level}", (CASE_DEPTH, CASE_INNER, 0.03), (cx, cy, surface - 0.015), WOOD, working)
            clear = (keep_clear or {}).get(level, ())
            books += book_row(f"{prefix}Row{level}", cy, surface, CASE_INNER / 2, clear,
                              collision=working and level == 2, x_spine=x_front + facing * 0.015, facing=facing)
        box(prefix + "Top", (CASE_DEPTH + 0.02, CASE_INNER + 0.07, 0.03), (cx, cy, CASE_TOP - 0.015), WOOD, working)
        return books

    # Room shell: warm wooden floor, cream walls and an aisle carpet.
    box("Floor", (6.2, 7.6, 0.10), (-0.4, -0.3, FLOOR_Z - 0.05), (0.58, 0.44, 0.30), True)
    for i in range(13):
        box(f"FloorSeam{i}", (6.2, 0.006, 0.001), (-0.4, -3.9 + i * 0.6, FLOOR_Z + 0.0005), (0.47, 0.34, 0.22))
    box("Carpet", (1.6, 5.6, 0.002), (0.25, -0.45, FLOOR_Z + 0.001), (0.24, 0.38, 0.40))
    for side in (-1, 1):
        box(f"CarpetBorder{side + 1}", (0.03, 5.6, 0.003), (0.25 + side * 0.785, -0.45, FLOOR_Z + 0.0015),
            (0.72, 0.62, 0.42))
    box("RearWall", (0.08, 7.6, 2.8), (2.1, -0.3, 1.36), (0.90, 0.87, 0.78))
    box("SideWall", (3.6, 0.08, 2.8), (0.30, 3.30, 1.36), (0.86, 0.84, 0.76))
    box("RearSkirting", (0.02, 7.6, 0.10), (2.05, -0.3, FLOOR_Z + 0.05), DARK_WOOD)
    box("SideSkirting", (3.6, 0.02, 0.10), (0.30, 3.25, FLOOR_Z + 0.05), DARK_WOOD)

    # Low working bookcases along the rear wall, with category signs on top.
    shelved = 0
    keep = {
        "A": {2: ((SHELVE_SLOT[1] - SLOT_HALF_GAP, SHELVE_SLOT[1] + SLOT_HALF_GAP),)},
        "B": {2: ((FETCH_BOOK[1] - SLOT_HALF_GAP, FETCH_BOOK[1] + SLOT_HALF_GAP),)},
    }
    sign_colors = {"A": (0.20, 0.42, 0.62), "B": (0.62, 0.32, 0.18), "C": (0.28, 0.50, 0.30)}
    for letter, cy in WORK_CASES.items():
        shelved += low_bookcase(f"Case{letter}", cy, keep_clear=keep.get(letter), working=letter in keep)
        box(f"Case{letter}Sign", (0.02, 0.32, 0.12), (CASE_FRONT_X + 0.16, cy, CASE_TOP + 0.075), sign_colors[letter])
        box(f"Case{letter}SignBand", (0.002, 0.24, 0.03), (CASE_FRONT_X + 0.149, cy, CASE_TOP + 0.075),
            (0.96, 0.95, 0.90))
    shelved += low_bookcase("CaseD", -3.05)
    # Yellow shelf-edge markers label the two task positions.
    for name, (x, y, _) in (("ShelveSlot", SHELVE_SLOT), ("Fetch", FETCH_BOOK)):
        box(f"{name}Marker", (0.004, 0.08, 0.006), (CASE_FRONT_X - 0.002, y, LEVELS[2] - 0.02), (0.95, 0.80, 0.20))

    # Windows above the low bookcases and on the side wall.
    for i, y in enumerate((-2.9, -1.0, 0.53, 2.12)):
        box(f"RearWindowFrame{i}", (0.03, 1.0, 0.86), (2.055, y, 1.86), WOOD)
        box(f"RearWindowGlass{i}", (0.012, 0.92, 0.78), (2.04, y, 1.86), (0.66, 0.80, 0.86))
        box(f"RearWindowMullion{i}", (0.014, 0.025, 0.78), (2.034, y, 1.86), (0.90, 0.88, 0.80))
    for i, x in enumerate((-1.75, -0.35)):
        box(f"SideWindowFrame{i}", (1.0, 0.03, 1.0), (x, 3.255, 1.75), WOOD)
        box(f"SideWindowGlass{i}", (0.92, 0.012, 0.92), (x, 3.24, 1.75), (0.66, 0.80, 0.86))
        box(f"SideWindowMullion{i}", (0.025, 0.014, 0.92), (x, 3.233, 1.75), (0.90, 0.88, 0.80))
    cylinder("ClockFace", 0.16, 0.03, (2.045, -1.83, 1.95), (0.96, 0.95, 0.90), axis="X")
    cylinder("ClockRim", 0.175, 0.02, (2.055, -1.83, 1.95), DARK_WOOD, axis="X")
    box("ClockHandHour", (0.004, 0.012, 0.09), (2.026, -1.83, 1.985), (0.1, 0.1, 0.1))
    box("ClockHandMinute", (0.004, 0.12, 0.010), (2.024, -1.79, 1.95), (0.1, 0.1, 0.1))

    # Circulation counter with the return and checkout boxes.
    counter_y, counter_len = -1.83, 1.36
    box("CounterTop", (0.48, counter_len, 0.04), (0.85, counter_y, COUNTER_TOP - 0.02), WOOD, True)
    box("CounterBody", (0.40, counter_len - 0.06, COUNTER_TOP - 0.04 - FLOOR_Z),
        (0.89, counter_y, (COUNTER_TOP - 0.04 + FLOOR_Z) / 2), (0.80, 0.74, 0.62), True)
    box("CounterFrontBand", (0.004, counter_len - 0.06, 0.10), (0.688, counter_y, 0.62), DARK_WOOD)
    box("CounterKick", (0.004, counter_len - 0.06, 0.08), (0.688, counter_y, FLOOR_Z + 0.04), DARK_WOOD)
    box_colors = {"Return": (0.70, 0.40, 0.16), "Checkout": (0.14, 0.45, 0.55)}
    for name, (bx, by, _) in (("Return", RETURN_BOX_BOOK), ("Checkout", CHECKOUT_BOOK)):
        color = box_colors[name]
        for side in (-1, 1):
            box(f"{name}BoxSide{side + 1}", (2 * BOX_HALF[0], 0.012, 0.06),
                (bx, by + side * BOX_HALF[1], COUNTER_TOP + 0.03), color, True)
            box(f"{name}BoxEnd{side + 1}", (0.012, 2 * BOX_HALF[1], 0.06),
                (bx + side * BOX_HALF[0], by, COUNTER_TOP + 0.03), color, True)
        box(f"{name}BoxFloor", (2 * BOX_HALF[0], 2 * BOX_HALF[1], 0.002), (bx, by, COUNTER_TOP + 0.001),
            tuple(0.8 * c for c in color))
        # Standing sign at the back of each box.
        box(f"{name}Sign", (0.012, 0.20, 0.13), (1.06, by, COUNTER_TOP + 0.075), color)
        box(f"{name}SignBand", (0.002, 0.15, 0.03), (1.053, by, COUNTER_TOP + 0.075), (0.96, 0.95, 0.90))
    box("MonitorStand", (0.06, 0.06, 0.12), (1.0, -2.40, COUNTER_TOP + 0.06), (0.15, 0.15, 0.16))
    box("MonitorScreen", (0.02, 0.15, 0.11), (0.99, -2.40, COUNTER_TOP + 0.17), (0.08, 0.09, 0.10))
    box("Keyboard", (0.12, 0.05, 0.012), (0.86, -2.40, COUNTER_TOP + 0.006), (0.20, 0.20, 0.22))
    box("Scanner", (0.06, 0.05, 0.04), (0.98, -1.23, COUNTER_TOP + 0.02), (0.18, 0.19, 0.20))

    # Book trolley waiting by the counter.
    tx, ty = 0.20, -3.05
    for level, z in enumerate((0.20, 0.55)):
        box(f"TrolleyShelf{level}", (0.36, 0.80, 0.02), (tx, ty, z), (0.55, 0.57, 0.60))
        book_row(f"TrolleyRow{level}", ty, z + 0.01, 0.38, x_spine=tx - 0.17)
    for sx in (-1, 1):
        for sy in (-1, 1):
            box(f"TrolleyPost{sx + 1}{sy + 1}", (0.025, 0.025, 0.80), (tx + sx * 0.17, ty + sy * 0.39, 0.38),
                (0.45, 0.47, 0.50))
            cylinder(f"TrolleyWheel{sx + 1}{sy + 1}", 0.03, 0.02, (tx + sx * 0.17, ty + sy * 0.39, FLOOR_Z + 0.03),
                     (0.1, 0.1, 0.1), axis="X")

    # Reading corner by the side windows.
    for t, (x, y) in enumerate(((-1.75, 2.55), (-0.35, 2.55))):
        box(f"ReadingTable{t}", (1.10, 0.62, 0.04), (x, y, 0.72), WOOD)
        for sx in (-1, 1):
            for sy in (-1, 1):
                box(f"ReadingLeg{t}{sx + 1}{sy + 1}", (0.04, 0.04, 0.72),
                    (x + sx * 0.50, y + sy * 0.26, (0.70 + FLOOR_Z) / 2), DARK_WOOD)
        for c, (cx, cy) in enumerate(((x - 0.28, y - 0.48), (x + 0.28, y - 0.48))):
            box(f"Chair{t}{c}Seat", (0.42, 0.40, 0.04), (cx, cy, 0.44), (0.32, 0.45, 0.40))
            box(f"Chair{t}{c}Back", (0.42, 0.04, 0.42), (cx, cy - 0.19, 0.67), (0.32, 0.45, 0.40))
            for sx in (-1, 1):
                for sy in (-1, 1):
                    box(f"Chair{t}{c}Leg{sx + 1}{sy + 1}", (0.03, 0.03, 0.46),
                        (cx + sx * 0.18, cy + sy * 0.17, (0.42 + FLOOR_Z) / 2), DARK_WOOD)
        cylinder(f"Lamp{t}Base", 0.07, 0.02, (x + 0.35, y + 0.12, 0.75), (0.20, 0.30, 0.22))
        cylinder(f"Lamp{t}Stem", 0.012, 0.30, (x + 0.35, y + 0.12, 0.90), (0.75, 0.66, 0.40))
        cylinder(f"Lamp{t}Shade", 0.10, 0.10, (x + 0.35, y + 0.12, 1.06), (0.22, 0.42, 0.30))
        for b in range(3):
            box(f"Table{t}Book{b}", (0.22, 0.16, 0.025), (x - 0.15 + 0.02 * b, y + 0.05, 0.755 + 0.026 * b),
                BOOK_PALETTE[(3 * t + b) % len(BOOK_PALETTE)])
    # Low window-seat shelf under the side windows.
    box("WindowShelf", (2.80, 0.30, 0.55), (-1.05, 3.10, (0.51 + FLOOR_Z) / 2), WOOD)
    for b, x in enumerate(np.arange(-2.3, 0.2, 0.32)):
        box(f"WindowShelfBook{b}", (0.03, 0.17, 0.22), (x, 3.08, 0.51 + 0.11), BOOK_PALETTE[b % len(BOOK_PALETTE)])
    # Plants frame the reading corner and the counter.
    for p, (x, y) in enumerate(((0.75, 2.95), (0.20, -3.70), (-2.55, 2.95))):
        cylinder(f"Plant{p}Pot", 0.16, 0.36, (x, y, FLOOR_Z + 0.18), (0.62, 0.36, 0.24))
        sphere(f"Plant{p}Leaves", 0.30, (x, y, 0.62), (0.22, 0.45, 0.22))
        sphere(f"Plant{p}LeavesTop", 0.20, (x + 0.05, y - 0.04, 0.88), (0.26, 0.52, 0.25))

    books = {}
    for name, xyz, color in (
        ("return_book", RETURN_BOX_BOOK, (0.66, 0.10, 0.08)),
        ("fetch_book", FETCH_BOOK, (0.10, 0.50, 0.25)),
    ):
        path = "/World/Book_" + name
        cfg = sim_utils.CuboidCfg(
            size=BOOK_SIZE,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(solver_position_iteration_count=32,
                                                         solver_velocity_iteration_count=8),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.001, rest_offset=0.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.18),
            physics_material=friction,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.92, 0.89, 0.80)),
        )
        books[name] = RigidObject(RigidObjectCfg(
            prim_path=path, spawn=cfg, init_state=RigidObjectCfg.InitialStateCfg(pos=(xyz[0], xyz[1], xyz[2] + 0.001))))
        for side in (-1, 1):
            box(f"Cover{side + 1}", (0.16, 0.002, 0.22), (0, side * 0.0165, 0), color, parent=path)
        box("Spine", (0.003, 0.035, 0.22), (-0.0785, 0, 0), color, parent=path)
        box("Tag", (0.001, 0.027, 0.050), (-0.0804, 0, 0.055), (0.98, 0.98, 0.95), parent=path)
    return books, {
        "room": "Manmaru library: low bookcases, circulation counter, reading corner",
        "case_top_m": CASE_TOP,
        "working_level_m": LEVELS[2],
        "shelve_slot": SHELVE_SLOT,
        "fetch_book": FETCH_BOOK,
        "return_box_book": RETURN_BOX_BOOK,
        "checkout_book": CHECKOUT_BOOK,
        "slot_clear_width_m": 2 * SLOT_HALF_GAP,
        "shelved_static_books": shelved,
        "static_prims": count["static"],
        "floor_z": FLOOR_Z,
    }

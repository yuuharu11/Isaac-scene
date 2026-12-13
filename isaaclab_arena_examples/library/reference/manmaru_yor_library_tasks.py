# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Manmaru YOR library tasks: shelve a returned book with two arms, or fetch a requested book to the counter.

shelve: the right reBot gripper picks the book from the book trolley beside bookcase A and tucks it close to the
body. The left gripper, closed into a narrow paddle, enters a gap that is too narrow for the held book and slides
the loose neighbouring books aside. The right arm then slides the book into the widened gap.

fetch_far / fetch_low: the robot leaves the counter, drives down the aisle to the bookcase holding the requested
book, grips the part of the book that sticks out of its row, slides it out along the shelf and carries it back to
stand it in the checkout box. fetch_far takes it from the top shelf of the farthest bookcase; fetch_low from the
bottom shelf, below the reach of a level gripper, so the gripper tilts down while the jaws stay level.

The spatula tasks swap all four fingers for BookFingers: printed fingers whose 30 mm wide blades reach 11 mm
past the original fingertips and thin to 2.5 mm over their last 26 mm. Open, a pair slides into the gaps on
both sides of a book and grips it 3.5 cm deep; closed, the pair is a 5 mm paddle that enters a narrow gap.

shelve_spatula: the shelving round with BookFingers. The right pair slides into the 9 mm gaps beside the trolley
book on a packed trolley shelf and takes it; the left paddle slides the loose books aside, and the right pair
carries the book into the widened gap and opens just enough to slide back out past it.

shelve_spatula_hold: the BookFinger shelving round in the dense variant of the row, where the gap is only 12 mm
and nine loose books leave little free shelf. At the trolley the closed left hand first enters the 9 mm gap beside
the trolley book and opens there to spread the loose trolley books aside; the right pair slides in, takes the book
and draws it straight out towards the aisle before lifting it. The left paddle pushes the loose books back and stays there to
hold the gap open; both tool centres meet in front of the body, the left one lower. The right pair brings the
book in 11 cm above its resting place, over the left jaw, lowers it into the held gap, and withdraws before the
left paddle lets go.

fetch_spatula: the requested book stands flush with its row on the top shelf of bookcase B, so nothing sticks
out to grip, and on one side only a 7 mm gap separates it from two loose books: too narrow for the open
BookFinger pair. The left paddle slides into that gap and pushes the loose books aside; then the right pair
slides in on both sides of the book, squeezes it and draws it out, and the book goes to the checkout box.

Grippers hold by friction only. The base is a floating, gravity-free articulation that hovers 3 mm above the
floor and follows a holonomic path through root velocity commands (the swerve modules are steered and spun to
match but do not carry load). The base only travels with both arms folded; once it stands in front of its
target, the working arm reaches straight forward along a Cartesian path solved by continuation, and draws back
before the base moves again. Each task is a separate run and video.
"""

import argparse
import json
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path

from isaaclab_arena_examples.library.reference.manmaru_yor_library_scene import (
    BOOK_SIZE,
    BOOKFINGER_FLUSH_GAP,
    BOX_HALF,
    CASE_FRONT_X,
    CHECKOUT_BOOK,
    COUNTER_TOP,
    DENSE_GAP_WIDTH,
    DENSE_NEIGHBOUR_HEIGHTS,
    DENSE_SLOT,
    DENSE_SLOT_WIDTH,
    FAR_BOOK,
    FLOOR_Z,
    FLUSH_BOOK,
    FLUSH_NEIGHBOUR_HEIGHTS,
    GAP_LOW,
    GAP_WIDTH,
    LEVELS,
    LOW_BOOK,
    NEIGHBOUR_HEIGHTS,
    PUSH,
    SHELVE_SLOT,
    SPINE_X,
    TROLLEY_BOOK,
    TROLLEY_LOOSE_HEIGHTS,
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
    add_bookfingers,
)

NEIGHBOURS = tuple(f"neighbour{i}" for i in range(len(NEIGHBOUR_HEIGHTS)))
"""Loose books the helper arm pushes in the shelve task."""
FLUSH_NEIGHBOURS = tuple(f"flush_neighbour{i}" for i in range(len(FLUSH_NEIGHBOUR_HEIGHTS)))
"""Loose books the left paddle pushes aside in the spatula fetch task."""
DENSE_NEIGHBOURS = tuple(f"neighbour{i}" for i in range(len(DENSE_NEIGHBOUR_HEIGHTS)))
"""Loose books the left paddle holds back in the dense shelving row."""
TROLLEY_NEIGHBOURS = tuple(f"trolley_neighbour{i}" for i in range(len(TROLLEY_LOOSE_HEIGHTS)))
"""Loose trolley books the left paddle holds aside while the right pair takes the trolley book in the dense task."""
BOOKS = ("trolley_book", *NEIGHBOURS, "far_book", "low_book", "flush_book", *FLUSH_NEIGHBOURS)
"""Dynamic books in the default scene."""
ARM_JOINTS = {"left": LEFT_ARM_JOINTS, "right": RIGHT_ARM_JOINTS}
SIDE_SIGN = {"right": 1.0, "left": -1.0}
HOVER = 0.003
"""Wheel clearance above the floor; the base is driven by root velocity, not wheel contact."""
GRIP_DEPTH = 0.025
"""Book centre ahead of the tool centre (fingertips); the gripper housing stays 2 cm off neighbouring spines."""
GRIP_ABOVE_CENTRE = 0.02
"""Tool centre above the book centre when grasping."""
OPEN, SQUEEZE = 0.03, 0.0
"""Finger joint magnitudes: open between neighbours, and closed 7 mm inside the 35 mm book."""
WORK_REACH = (0.475, -0.21, 0.20)
"""Right tool centre in the work pose, relative to the base (X, Y) and the mounting plate (Z); the left mirrors Y."""
CARRY_TCP_Z = 1.16
"""Tool height while carrying: the book bottom clears the other trolley books."""
TUCK = (0.25, -0.26, 0.25)
"""Right tool centre while the helper works: the held book stays 5 cm in front of the bookcase."""
PITCHED_TUCK = (0.28, -0.26, 0.05)
"""Right tool centre while carrying with the gripper tilted down."""
PUSH_TCP = (1.325, 0.08)
"""Helper tool centre X and height above the shelf board while pushing the loose books."""
FINGER_FORCE = 20.0
"""Finger force limit in newtons (the URDF lists 8 N); with rubber pads this holds the cantilevered book."""
PAD_FRICTION = 1.5
"""Static and dynamic friction of the finger pads (averaged with the book's 0.5)."""
FETCH_GRIP_DEPTH = 0.04
"""Book centre ahead of the tool centre when fetching: the jaws hold the protruding part, 2 cm clear of the row."""
CASE_EXIT_X = CASE_FRONT_X - 0.055
"""The requested book is slid out until its back edge is here, clear of the case before it is lifted."""
BOOKFINGER_TIP = 0.011
"""Distance of the BookFinger tips ahead of the tool centre (the original fingertips)."""
BOOKFINGER_INSERT = 0.035
"""Depth the open BookFinger pair enters a row past the book spines; at the spines the blades are 3.9 mm thick."""
SPATULA_GRIP_DEPTH = BOOK_SIZE[0] / 2 + BOOKFINGER_TIP - BOOKFINGER_INSERT
"""Book centre ahead of the tool centre when the BookFinger pair holds a book."""
PADDLE_INSERT = 0.025
"""Depth the closed BookFinger paddle enters a gap, all within the blades' thin part."""
HOLD_PADDLE_INSERT = 0.04
"""Paddle depth in the dense row: deeper pushes reach nearer the middle of the loose books, so they slide instead
of turning about their back ends; at the spines the paddle is 9 mm thick, inside the 12 mm gap."""
PADDLE_HALF = 0.0025
"""Half the thickness of the closed BookFinger paddle."""
BF_OPEN, BF_SLIDE, BF_SQUEEZE, BF_PADDLE = 0.03, BOOK_SIZE[1] / 2 + 0.002, BOOK_SIZE[1] / 2 - 0.007, 0.0
"""BookFinger joint magnitudes (inner blade face from the jaw centre): open, sliding in 2 mm clear of a book,
squeezing 7 mm inside the 35 mm book, and closed into a paddle."""
FLUSH_PUSH = 0.03
"""Distance the left paddle slides the loose books away from the flush book."""
BLADE_BACK_OFF = 0.006
"""Distance the left paddle moves back off the pushed books before withdrawing."""
BLADE_GAP_MARGIN = 0.003
"""Distance of the left paddle from the loose book it starts to push in the shelve tasks."""
DENSE_PUSH = DENSE_SLOT_WIDTH - DENSE_GAP_WIDTH + 2 * PADDLE_HALF + BLADE_GAP_MARGIN
"""Distance the left paddle slides the loose books in the dense row, so it holds them back at the slot edge."""
HOLD_DROP = 0.08
"""Height of the right tool centre over the left one while the left paddle holds the gap open."""
HOLD_RAISE = 0.11
"""Height above its resting place at which the book enters the held gap, clear of the left jaw, before it is lowered."""
HOLD_BACK_OFF = 0.003
"""Distance the holding paddle moves back off the loose books before withdrawing; the shelved book is 8 mm away."""
TROLLEY_PADDLE_OFFSET = 0.0055
"""Paddle centre from the trolley book face in the 9 mm trolley gap."""
TROLLEY_PUSH = 0.025
"""Distance the opening left BookFingers spread the loose trolley books away from the trolley book."""
TROLLEY_PULL = BOOK_SIZE[0] + 0.01
"""Distance the right pair draws the trolley book straight out of the row before lifting it."""
TROLLEY_PULL_RISE = 0.005
"""Rise of the trolley book while it is drawn out, so it slides clear of the shelf."""
SPATULA_TUCK = (0.23, -0.26, 0.25)
"""Right tool centre while carrying a book held on the BookFingers."""
AISLE_X = 0.30
"""Base X while driving along the aisle between the counter and the bookcases."""
CARRY_LIFT = 0.30
"""Lift while carrying a fetched book."""
PITCHED_CARRY_LIFT = 0.50
"""Lift while carrying with the gripper tilted down; the tucked book then rides above the counter top."""
BOX_CLEARANCE = 0.08
"""Extra tool height over the standing height in the box, so the book bottom clears the box walls."""
LOW_PITCH = 30.0
"""Downward gripper tilt (degrees) for the bottom shelf, below the reach of a level gripper."""
LOW_REACH_X = 0.40
"""Forward tool-centre offset of the tilted work pose."""
REACH = 0.22
"""Distance the tool centre travels straight forward from the drawn-back pose to the work pose."""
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
    fingers: dict = field(default_factory=dict)
    settle: float = 0.0


def plate_offset(ik):
    """Return the mounting plate height above base_footprint at zero lift."""
    return float(ik.link_pose("mounting_plate", {})[2, 3])


def pitched(degrees):
    """Return a forward approach direction tilted down by the given angle."""
    angle = np.radians(degrees)
    return (float(np.cos(angle)), 0.0, float(-np.sin(angle)))


class Planner:
    """Build timed segments; the base only travels while the arms hold still.

    Each arm has a work pose: a tool centre relative to the mounting plate and an approach direction. The arm
    reaches it straight forward from a drawn-back pose along a Cartesian path solved by continuation, which keeps
    the elbow-up branch and a level jaw stroke.
    """

    def __init__(self, ik, base, lift):
        self.ik = ik
        self.z0 = FLOOR_Z + HOVER
        self.plate0 = plate_offset(ik)
        self.base, self.lift = tuple(base), lift
        self.segments = []
        """Planned segments in order."""
        self.work = {}
        self.approach = {side: (1.0, 0.0, 0.0) for side in ARM_JOINTS}
        self.q_work = {}
        self.q = {side: self.stow_q(side, lift) for side in ARM_JOINTS}
        self.tcp = dict(STOW)
        for side in ARM_JOINTS:
            self.set_work(side, (WORK_REACH[0], SIDE_SIGN[side] * WORK_REACH[1], WORK_REACH[2]))
        self.initial = {LIFT_JOINTS[0]: lift}
        """Initial joint targets by name."""
        for side, names in ARM_JOINTS.items():
            self.initial.update(dict(zip(names, map(float, self.q[side]))))

    def stow_q(self, side, lift):
        """Return the joints of the folded travel pose."""
        goal = np.array(STOW[side]) + [0, 0, self.plate0 + lift]
        q, error = self.ik.solve(side, goal, lift)
        assert error < 0.003, f"Stow unreachable: {side} {error:.4f}"
        return q

    def set_work(self, side, tcp, approach=(1.0, 0.0, 0.0)):
        """Set the work pose of one arm (tool centre relative to the plate) and solve it from home."""
        q, error = self.ik.solve(side, np.array(tcp) + [0, 0, self.plate0], 0.0, approach=approach, restarts=0)
        assert error < 0.002, f"{side} work pose {tcp} unreachable ({error:.4f} m)"
        self.work[side], self.q_work[side] = tuple(tcp), q

    def lift_for(self, tcp_z, side="right"):
        """Return the lift that puts the work-pose tool centre at a world height."""
        lift = tcp_z - self.z0 - self.plate0 - self.work[side][2]
        assert 0.0 <= lift <= 0.6, f"Tool height {tcp_z:.3f} m needs lift {lift:.3f}"
        return lift

    def base_for(self, point, side, depth=0.0):
        """Return the base position that puts the work-pose tool centre depth behind a point (X, Y)."""
        return (point[0] - depth - self.work[side][0], point[1] - self.work[side][1])

    def reach_tcp(self, side, y=0.0):
        """Return the tool centre drawn back REACH from the work pose, at the same height."""
        x, wy, z = self.work[side]
        return (x - REACH, wy + y, z)

    def move(self, phase, duration, base=None, lift=None, fingers=None, settle=0.0):
        """Append a base, lift and finger motion with the arms held."""
        base = self.base if base is None else tuple(base)
        lift = self.lift if lift is None else lift
        self.segments.append(Segment(phase, duration, base, lift, {}, fingers or {}, settle))
        self.base, self.lift = base, lift

    def joint_move(self, phase, duration, side, q, tcp, lift=None, fingers=None):
        """Append a joint-space move of one arm, optionally with lift and finger changes."""
        lift = self.lift if lift is None else lift
        path = np.linspace(self.q[side], q, 25)
        self.segments.append(Segment(phase, duration, self.base, lift, {side: path}, fingers or {}))
        self.q[side], self.tcp[side], self.lift = q, tuple(tcp), lift

    def solve_path(self, side, start, goal, q, label):
        """Return joints along a straight tool-centre line, continued from q with the current approach."""
        path = [q]
        for s in np.linspace(0.0, 1.0, 49)[1:]:
            point = np.array(start) + (np.array(goal) - start) * s + [0, 0, self.plate0]
            q, error = self.ik.solve(side, point, 0.0, approach=self.approach[side], seed=path[-1], restarts=0)
            assert error < 0.002, f"{label}: tool centre {goal} unreachable ({error:.4f} m)"
            assert np.abs(q - path[-1]).max() < 0.25, f"{label}: IK branch jump"
            path.append(q)
        return np.array(path)

    def ready(self, phase, duration, side, fingers=None, approach=(1.0, 0.0, 0.0)):
        """Swing one arm from wherever it is to its drawn-back pose in front of the work pose."""
        self.approach[side] = approach
        tcp = self.reach_tcp(side)
        q = self.solve_path(side, self.work[side], tcp, self.q_work[side], phase)[-1]
        self.joint_move(phase, duration, side, q, tcp, fingers=fingers)

    def cart_move(self, phase, duration, side, goal, settle=0.0, fingers=None):
        """Append a straight tool-centre path of one arm (relative to the plate), optionally moving the fingers."""
        path = self.solve_path(side, self.tcp[side], goal, self.q[side], phase)
        self.segments.append(Segment(phase, duration, self.base, self.lift, {side: path}, fingers or {}, settle))
        self.q[side], self.tcp[side] = path[-1], tuple(goal)

    def stow(self, phase, side, fingers=None):
        """Fold one arm into the travel pose, raising the lift slightly."""
        lift = self.lift + 0.04
        self.joint_move(phase, 2.5, side, self.stow_q(side, lift), STOW[side], lift=lift, fingers=fingers)
        self.approach[side] = (1.0, 0.0, 0.0)


def pick_trolley_book(p, spatula):
    """Take the trolley book with the right gripper and tuck it close to the body.

    Args:
        p: Planner beside the trolley.
        spatula: Slide the BookFinger pair into the gaps on both sides of the book, instead of gripping it with the
            pads.

    Returns:
        Distance of the book centre ahead of the tool centre.
    """
    depth = SPATULA_GRIP_DEPTH if spatula else GRIP_DEPTH
    p.move("start", 1.5, fingers={"left": OPEN, "right": OPEN})
    p.move("pick/drive_to_trolley", 4.5, base=p.base_for(TROLLEY_BOOK, "right", depth), settle=0.3)
    p.move("pick/set_height", 2.0, lift=p.lift_for(TROLLEY_BOOK[2] + GRIP_ABOVE_CENTRE))
    p.ready("pick/ready_arm", 2.5, "right", fingers={"right": BF_SLIDE} if spatula else None)
    p.cart_move("pick/reach", 2.5, "right", p.work["right"], settle=0.5)
    p.move("pick/grip", 1.5, fingers={"right": BF_SQUEEZE if spatula else SQUEEZE}, settle=0.5)
    p.move("pick/lift_book", 2.0, lift=p.lift_for(CARRY_TCP_Z))
    p.cart_move("pick/retract", 2.0, "right", p.reach_tcp("right"))
    p.cart_move("pick/tuck_book", 2.0, "right", SPATULA_TUCK if spatula else TUCK)
    return depth


def plan_shelve(p, spatula=False):
    """Take the trolley book, widen the shelf gap with the left arm, and shelve the book with the right arm.

    Args:
        p: Planner beside the trolley.
        spatula: Hold the book on the BookFinger pair and widen the gap with the left BookFinger paddle, instead of
            gripping the book with the pads and pushing with the closed left jaw.
    """
    work = p.work
    depth = pick_trolley_book(p, spatula)
    p.move("pick/lower_lift", 2.0, lift=p.lift_for(LEVELS[2] + PUSH_TCP[1]))
    if spatula:
        # The paddle enters just short of the first loose book, so it pushes that book the full distance.
        paddle_widen_gap(p, GAP_LOW + GAP_WIDTH - PADDLE_HALF - BLADE_GAP_MARGIN, PUSH, 3.5)
    else:
        # Left arm closes into a paddle, enters the narrow gap and slides the loose books aside.
        gap = p.base_for((PUSH_TCP[0], GAP_LOW + GAP_WIDTH / 2), "left")
        p.move("gap/drive_to_gap", 3.5, base=(0.30, gap[1]))
        p.move("gap/approach_shelf", 3.5, base=gap, settle=0.3)
        p.ready("gap/ready_arm", 2.5, "left", fingers={"left": SQUEEZE})
        p.cart_move("gap/insert_paddle", 3.0, "left", work["left"], settle=0.5)
        wx, wy, wz = work["left"]
        p.cart_move("gap/push_books", 3.5, "left", (wx, wy + PUSH, wz), settle=0.5)
        p.cart_move("gap/withdraw", 2.5, "left", p.reach_tcp("left", PUSH))
        p.stow("gap/stow_arm", "left", fingers={"left": OPEN})
    # Right arm slides the book into the widened gap.
    p.move("shelve/drive_to_slot", 3.5, base=p.base_for(SHELVE_SLOT, "right", depth), settle=0.3)
    p.cart_move("shelve/untuck_book", 2.5, "right", p.reach_tcp("right"))
    # Book bottom 8 mm above the shelf board before sliding in.
    p.move("shelve/set_height", 2.0, lift=p.lift_for(SHELVE_SLOT[2] + GRIP_ABOVE_CENTRE + 0.008))
    p.cart_move("shelve/insert_book", 4.5, "right", work["right"], settle=0.5)
    # BookFingers open only to their sliding width, so they do not shove the books beside the slot.
    p.move("shelve/release", 1.5, fingers={"right": BF_SLIDE if spatula else OPEN}, settle=0.5)
    p.cart_move("shelve/withdraw", 2.5, "right", p.reach_tcp("right"))
    p.stow("shelve/stow_arm", "right")
    p.move("leave", 3.0, base=(p.base[0] - 0.30, p.base[1]))
    p.move("done", 2.0)


def pick_trolley_book_held(p):
    """Hold the loose trolley books aside with the left paddle while the right BookFinger pair takes the trolley book.

    Args:
        p: Planner beside the trolley.
    """
    # At its depth the paddle is 9 mm thick: it enters 1 mm clear of the trolley book, nudging only the loose book,
    # so the trolley book stays put for the right pair.
    paddle_y = TROLLEY_BOOK[1] + BOOK_SIZE[1] / 2 + TROLLEY_PADDLE_OFFSET
    spread = paddle_y + TROLLEY_PUSH - TROLLEY_BOOK[1]
    p.set_work("right", (WORK_REACH[0], -spread / 2, WORK_REACH[2]))
    reach_x = WORK_REACH[0] - (BOOKFINGER_INSERT - HOLD_PADDLE_INSERT)
    p.set_work("left", (reach_x, spread / 2 - TROLLEY_PUSH, WORK_REACH[2] - HOLD_DROP))
    p.move("start", 1.5, fingers={"left": OPEN, "right": OPEN})
    base = p.base_for(TROLLEY_BOOK, "right", SPATULA_GRIP_DEPTH)
    p.move("pick/drive_to_trolley", 4.5, base=base, settle=0.3)
    p.move("pick/set_height", 2.0, lift=p.lift_for(TROLLEY_BOOK[2] + GRIP_ABOVE_CENTRE))
    p.ready("pick/ready_paddle", 2.5, "left", fingers={"left": BF_PADDLE})
    p.cart_move("pick/insert_paddle", 3.0, "left", p.work["left"], settle=0.5)
    lx, ly, lz = p.work["left"]
    # The left hand opens in the gap while its wrist follows the outer finger, so the inner finger stays on the
    # trolley book's face and only the outer finger spreads the loose books.
    half = TROLLEY_PUSH / 2
    p.cart_move("pick/open_gap", 3.0, "left", (lx, ly + half, lz), settle=0.5, fingers={"left": half})
    # The open hand holds the loose trolley books aside while the right pair slides in above it, beside the book.
    p.ready("pick/ready_arm", 2.5, "right", fingers={"right": BF_SLIDE})
    p.cart_move("pick/reach", 2.5, "right", p.work["right"], settle=0.5)
    p.move("pick/grip", 1.5, fingers={"right": BF_SQUEEZE}, settle=0.5)
    eased = half - HOLD_BACK_OFF
    p.cart_move("pick/release_books", 1.0, "left", (lx, ly + eased, lz), settle=0.3, fingers={"left": eased})
    p.cart_move("pick/withdraw_hand", 2.0, "left", p.reach_tcp("left", eased))
    # The book is drawn straight out towards the aisle, past the withdrawn left hand, before anything lifts it.
    rx, ry, rz = p.work["right"]
    p.cart_move("pick/pull_out", 3.0, "right", (rx - TROLLEY_PULL, ry, rz + TROLLEY_PULL_RISE), settle=0.3)
    p.stow("pick/stow_hand", "left", fingers={"left": OPEN})
    # Out of the row the book needs no carry height: it is tucked where it is and the lift goes to the shelf.
    p.cart_move("pick/tuck_book", 2.0, "right", SPATULA_TUCK)


def plan_shelve_hold(p):
    """Take the trolley book on the right BookFingers, hold the dense row's gap open with the left paddle, and
    lower the book into the held gap.

    Args:
        p: Planner beside the trolley.
    """
    pick_trolley_book_held(p)
    paddle_y = GAP_LOW + DENSE_GAP_WIDTH - PADDLE_HALF - BLADE_GAP_MARGIN
    spread = paddle_y + DENSE_PUSH - DENSE_SLOT[1]
    p.set_work("right", (WORK_REACH[0], -spread / 2, WORK_REACH[2]))
    reach_x = WORK_REACH[0] - (BOOKFINGER_INSERT - HOLD_PADDLE_INSERT)
    p.set_work("left", (reach_x, spread / 2 - DENSE_PUSH, WORK_REACH[2] - HOLD_DROP))
    # Book bottom 8 mm above the board once lowered; the base then stays put until both arms are out.
    base = p.base_for(DENSE_SLOT, "right", SPATULA_GRIP_DEPTH)
    p.move("pick/lower_lift", 2.0, lift=p.lift_for(DENSE_SLOT[2] + GRIP_ABOVE_CENTRE + 0.008))
    p.move("gap/drive_to_shelf", 3.5, base=(AISLE_X, base[1]))
    p.move("gap/approach_shelf", 2.5, base=base, settle=0.3)
    p.ready("gap/ready_arm", 2.5, "left", fingers={"left": BF_PADDLE})
    p.cart_move("gap/insert_blade", 3.0, "left", p.work["left"], settle=0.5)
    lx, ly, lz = p.work["left"]
    p.cart_move("gap/push_books", 3.5, "left", (lx, ly + DENSE_PUSH, lz), settle=0.5)
    # The paddle stays, holding the loose books back, while the right pair brings the book in above the gap.
    rx, ry, rz = p.work["right"]
    p.cart_move("shelve/untuck_book", 3.0, "right", (rx - REACH, ry, rz + HOLD_RAISE))
    p.cart_move("shelve/reach_over_gap", 3.5, "right", (rx, ry, rz + HOLD_RAISE), settle=0.3)
    p.cart_move("shelve/lower_book", 3.0, "right", p.work["right"], settle=0.5)
    p.move("shelve/release", 1.5, fingers={"right": BF_SLIDE}, settle=0.5)
    p.cart_move("shelve/withdraw", 2.5, "right", p.reach_tcp("right"))
    back = DENSE_PUSH - HOLD_BACK_OFF
    p.cart_move("gap/release_books", 1.0, "left", (lx, ly + back, lz), settle=0.3)
    p.cart_move("gap/withdraw", 2.5, "left", p.reach_tcp("left", back))
    p.stow("gap/stow_arm", "left", fingers={"left": OPEN})
    p.stow("shelve/stow_arm", "right")
    p.move("leave", 3.0, base=(p.base[0] - 0.30, p.base[1]))
    p.move("done", 2.0)


def paddle_widen_gap(p, paddle_y, push, travel, lift=None):
    """Drive to a shelf gap and widen it towards +Y with the closed left BookFinger paddle.

    Args:
        p: Planner in the aisle.
        paddle_y: World Y of the paddle centre in the gap.
        push: Distance the paddle slides towards +Y.
        travel: Seconds to drive along the aisle.
        lift: Lift to set once in front of the shelf; None keeps the current lift.
    """
    base = p.base_for((SPINE_X - BOOKFINGER_TIP + PADDLE_INSERT, paddle_y), "left")
    p.move("gap/drive_to_shelf", travel, base=(AISLE_X, base[1]))
    p.move("gap/approach_shelf", 2.5, base=base, settle=0.3)
    if lift is not None:
        p.move("gap/set_height", 2.0, lift=lift)
    p.ready("gap/ready_arm", 2.5, "left", fingers={"left": BF_PADDLE})
    p.cart_move("gap/insert_blade", 3.0, "left", p.work["left"], settle=0.5)
    wx, wy, wz = p.work["left"]
    p.cart_move("gap/push_books", 3.5, "left", (wx, wy + push, wz), settle=0.5)
    # Back the paddle off the pushed book first, so friction does not drag it out while withdrawing.
    back = push - BLADE_BACK_OFF
    p.cart_move("gap/release_books", 1.0, "left", (wx, wy + back, wz), settle=0.3)
    p.cart_move("gap/withdraw", 2.5, "left", p.reach_tcp("left", back))
    p.stow("gap/stow_arm", "left", fingers={"left": OPEN})


def widen_flush_gap(p, book, lift):
    """Drive to the flush book and widen the narrow gap on its high side with the left paddle.

    Args:
        p: Planner in the aisle.
        book: Flush book centre.
        lift: Lift of the right grip; the left paddle works at the same height.
    """
    p.set_work("left", (WORK_REACH[0], -WORK_REACH[1], p.work["right"][2]))
    paddle_widen_gap(p, book[1] + BOOK_SIZE[1] / 2 + BOOKFINGER_FLUSH_GAP / 2, FLUSH_PUSH, 7.0, lift)
    # Stowing raised the lift; bring it back to the grip height.
    p.move("fetch/set_height", 1.5, lift=lift)


def plan_fetch(p, book, pitch, reach_x, spatula=False):
    """Pull a requested book from its shelf, carry it down the aisle and stand it in the checkout box.

    Args:
        p: Planner at the counter.
        book: Book centre on the shelf.
        pitch: Downward tilt of the gripper in degrees (the jaw stroke stays level, so the book stays upright).
        reach_x: Forward tool-centre offset of the work pose from the base.
        spatula: Slide the BookFinger pair in beside a flush book, instead of gripping the part that sticks out.
    """
    depth = SPATULA_GRIP_DEPTH if spatula else FETCH_GRIP_DEPTH
    grip_z = book[2] + GRIP_ABOVE_CENTRE
    # Lowest lift that reaches the grip height, so low shelves need the least forward lean.
    lift = float(np.clip(grip_z - p.z0 - p.plate0 - WORK_REACH[2], 0.02, 0.6))
    p.set_work("right", (reach_x, WORK_REACH[1], grip_z - p.z0 - p.plate0 - lift), pitched(pitch))
    p.move("start", 1.5, fingers={"left": OPEN, "right": OPEN})
    shelf = p.base_for(book, "right", depth)
    p.move("fetch/drive_to_aisle", 2.5, base=(AISLE_X, p.base[1]))
    if spatula:
        widen_flush_gap(p, book, lift)
        p.move("fetch/shift_to_book", 3.0, base=shelf, settle=0.3)
    else:
        p.move("fetch/drive_to_shelf", 7.0, base=(AISLE_X, shelf[1]))
        p.move("fetch/approach_shelf", 2.5, base=shelf, settle=0.3)
        p.move("fetch/set_height", 2.0, lift=lift)
    # BookFingers close to just wider than the book, so they fit the gaps beside it.
    p.ready("fetch/ready_arm", 2.5, "right", fingers={"right": BF_SLIDE} if spatula else None, approach=pitched(pitch))
    p.cart_move("fetch/slide_in_blades" if spatula else "fetch/reach", 2.5, "right", p.work["right"], settle=0.5)
    p.move("fetch/grip", 1.5, fingers={"right": BF_SQUEEZE if spatula else SQUEEZE}, settle=0.5)
    wx, wy, wz = p.work["right"]
    # Slide the book out along the shelf, raised a few millimetres so it does not drag on the board.
    pull = book[0] + BOOK_SIZE[0] / 2 - CASE_EXIT_X
    p.cart_move("fetch/pull_out", 3.0, "right", (wx - pull, wy, wz + 0.006), settle=0.3)
    p.move("fetch/raise_book", 2.5, lift=max(lift, CARRY_LIFT if pitch == 0 else PITCHED_CARRY_LIFT))
    # The checkout work pose keeps the tilt, so the held book stays upright.
    p.set_work("right", WORK_REACH, pitched(pitch))
    tuck = SPATULA_TUCK if spatula else TUCK if pitch == 0 else PITCHED_TUCK
    p.cart_move("fetch/tuck_book", 3.0, "right", tuck)
    counter = p.base_for(CHECKOUT_BOOK, "right", depth)
    p.move("carry/back_off", 2.5, base=(AISLE_X, p.base[1]))
    p.move("carry/drive_to_counter", 8.0, base=(AISLE_X, counter[1]))
    p.move("carry/approach_counter", 2.0, base=counter, settle=0.3)
    # Book bottom clears the box walls while the arm reaches over the box.
    over = CHECKOUT_BOOK[2] + GRIP_ABOVE_CENTRE + BOX_CLEARANCE
    # Untuck before lowering, so the tucked book never sinks towards the counter edge.
    p.cart_move("checkout/untuck_book", 2.5, "right", p.reach_tcp("right"))
    p.move("checkout/set_height", 2.0, lift=p.lift_for(over))
    p.cart_move("checkout/reach_over_box", 2.5, "right", p.work["right"], settle=0.3)
    p.move("checkout/lower_book", 2.5, lift=p.lift_for(CHECKOUT_BOOK[2] + GRIP_ABOVE_CENTRE + 0.006), settle=0.3)
    p.move("checkout/release", 1.5, fingers={"right": OPEN}, settle=0.5)
    p.move("checkout/raise_jaws", 2.0, lift=p.lift_for(over))
    p.cart_move("checkout/withdraw", 2.5, "right", p.reach_tcp("right"))
    p.stow("checkout/stow_arm", "right")
    p.move("leave", 3.0, base=(p.base[0] - 0.30, p.base[1]))
    p.move("done", 2.0)


TASKS = {
    "shelve": {
        "title": "two-arm shelving: right arm takes the trolley book, left arm widens the gap, right arm shelves",
        "video": "manmaru-yor-two-arm-shelving",
        "book": "trolley_book",
        "start": (0.0, -0.25),
    },
    "shelve_spatula": {
        "title": (
            "two-arm BookFinger shelving: the right pair takes the book from a packed trolley, the left paddle widens"
            " the gap, the right pair slides the book in"
        ),
        "video": "manmaru-yor-spatula-two-arm-shelving",
        "book": "trolley_book",
        "start": (0.0, -0.25),
        "spatula": True,
    },
    "shelve_spatula_hold": {
        "title": (
            "two-arm BookFinger shelving into a tight gap: the left paddle pushes the loose books back and holds them"
            " while the right pair lowers the book into the gap"
        ),
        "video": "manmaru-yor-spatula-hold-gap-shelving",
        "book": "trolley_book",
        "start": (0.0, -0.25),
        "spatula": True,
        "dense": True,
    },
    "fetch_far": {
        "title": (
            "fetch: pull a protruding book from the top shelf of the far bookcase C and stand it in the checkout box"
        ),
        "video": "manmaru-yor-fetch-far-shelf",
        "book": "far_book",
        "start": (0.05, -1.34),
    },
    "fetch_low": {
        "title": (
            "fetch: pull a protruding book from the bottom shelf of bookcase B with the gripper tilted down, and stand"
            " it in the checkout box"
        ),
        "video": "manmaru-yor-fetch-low-shelf",
        "book": "low_book",
        "start": (0.05, -1.34),
    },
    "fetch_spatula": {
        "title": (
            "two-arm BookFinger fetch: the left paddle widens the narrow gap beside a flush book on the top shelf of"
            " bookcase B, the right pair slides in beside the book, draws it out and stands it in the checkout box"
        ),
        "video": "manmaru-yor-spatula-two-arm-fetch",
        "book": "flush_book",
        "start": (0.05, -1.34),
        "spatula": True,
    },
}
"""Task name: report title, video name, the book it moves, the start base position, whether the grippers carry
BookFingers and whether the shelving row is the dense variant."""


def task_books(task):
    """Return the names of the dynamic books in the scene of a task."""
    if TASKS[task].get("dense", False):
        return (
            "trolley_book",
            *TROLLEY_NEIGHBOURS,
            *DENSE_NEIGHBOURS,
            "far_book",
            "low_book",
            "flush_book",
            *FLUSH_NEIGHBOURS,
        )
    return BOOKS


def plan(ik, task):
    """Return the timed segments of a task.

    Args:
        ik: ManmaruKinematics instance.
        task: Key of TASKS.

    Returns:
        Segments and the initial joint targets by name.
    """
    p = Planner(ik, TASKS[task]["start"], 0.10)
    if task == "shelve_spatula_hold":
        plan_shelve_hold(p)
    elif task.startswith("shelve"):
        plan_shelve(p, TASKS[task].get("spatula", False))
    elif task == "fetch_far":
        plan_fetch(p, FAR_BOOK, 0.0, WORK_REACH[0])
    elif task == "fetch_low":
        plan_fetch(p, LOW_BOOK, LOW_PITCH, LOW_REACH_X)
    else:
        plan_fetch(p, FLUSH_BOOK, 0.0, WORK_REACH[0], spatula=True)
    return p.segments, p.initial


def task_checks(task, final, upright, lifted, book_track):
    """Return the physical success checks of a task from final book poses and tracks.

    Args:
        task: Key of TASKS.
        final: Final pose (xyz + xyzw) of each dynamic book.
        upright: Z component of each book's up axis at the end.
        lifted: Highest rise of each book in metres.
        book_track: Sampled [time, x, y, z] of each book.

    Returns:
        Mapping of check name to bool.
    """
    book = TASKS[task]["book"]
    pushed = {
        "shelve": NEIGHBOURS,
        "shelve_spatula": NEIGHBOURS,
        "shelve_spatula_hold": (*DENSE_NEIGHBOURS, *TROLLEY_NEIGHBOURS),
        "fetch_spatula": FLUSH_NEIGHBOURS,
    }.get(task, ())
    others = [name for name in task_books(task) if name != book and name not in pushed]
    checks = {
        "book_upright": bool(upright[book] > np.cos(np.radians(10))),
        "book_lifted_over_10cm": bool(lifted[book] > 0.10),
        "other_books_undisturbed": all(
            np.linalg.norm(final[name][:3] - np.array(book_track[name][0][1:])) < 0.01 for name in others
        ),
    }
    if pushed:
        first = book_track[pushed[0]]
        checks["gap_widened_over_25mm"] = bool(first[-1][2] - first[0][2] > 0.025)
        # Pushed books stay upright, on the board and in the row (not dragged out by the tool).
        checks["neighbours_upright_in_row"] = all(
            upright[name] > np.cos(np.radians(15))
            and abs(final[name][2] - book_track[name][0][3]) < 0.01
            and abs(final[name][0] - book_track[name][0][1]) < 0.01
            for name in pushed
        )
    if task.startswith("shelve"):
        shelved = final[book]
        slot = DENSE_SLOT if TASKS[task].get("dense", False) else SHELVE_SLOT
        checks["book_in_widened_gap"] = bool(
            abs(shelved[0] - slot[0]) < 0.03 and abs(shelved[1] - slot[1]) < 0.015 and abs(shelved[2] - slot[2]) < 0.01
        )
    else:
        x, y, z = final[book][:3]
        checks["book_in_checkout_box"] = bool(
            abs(x - CHECKOUT_BOOK[0]) < BOX_HALF[0] - 0.02
            and abs(y - CHECKOUT_BOOK[1]) < BOX_HALF[1] - 0.02
            and COUNTER_TOP < z < COUNTER_TOP + 0.15
        )
    return checks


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
    """Execute the library round and record measured poses."""
    import torch
    from scipy.spatial.transform import Rotation

    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation

    from isaaclab_arena_examples.library.common.crowded_capture import GenericCapture
    from isaaclab_arena_examples.library.reference.manmaru_yor_library_scene import create_manmaru_library
    from isaaclab_arena_examples.library.robots.manmaru_yor_kinematics import ManmaruKinematics
    from isaaclab_arena_examples.library.robots.manmaru_yor_robot import capture_colors, make_manmaru_yor_cfg

    ik = ManmaruKinematics()
    segments, initial = plan(ik, args.task)
    animator = SwerveAnimator(ik)
    dt = 1 / 240
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt, device="cpu", use_fabric=False))
    spatula = TASKS[args.task].get("spatula", False)
    books, metadata = create_manmaru_library(sim, dense=TASKS[args.task].get("dense", False), bookfinger=spatula)
    book_names = task_books(args.task)
    z0 = FLOOR_Z + HOVER
    cfg = make_manmaru_yor_cfg(position=(*segments[0].base, z0))
    cfg.spawn.articulation_props.fix_root_link = False
    cfg.spawn.activate_contact_sensors = False
    cfg.init_state.joint_pos = {
        **initial,
        **{n: s * OPEN for side in ARM_JOINTS for n, s in zip(FINGER_JOINTS[side], (1, -1))},
    }
    cfg.actuators["fingers"].effort_limit_sim = FINGER_FORCE
    robot = Articulation(cfg)
    if spatula:
        for side in ARM_JOINTS:
            add_bookfingers(sim.stage, cfg.prim_path, side)
    pad = sim_utils.RigidBodyMaterialCfg(static_friction=PAD_FRICTION, dynamic_friction=PAD_FRICTION)
    pad.func("/World/Materials/GripperPad", pad)
    from pxr import Usd, UsdPhysics, UsdShade

    # Colliders may be instance proxies, so bind on the finger bodies and let them inherit.
    material = UsdShade.Material(sim.stage.GetPrimAtPath("/World/Materials/GripperPad"))
    pads = [
        prim
        for prim in Usd.PrimRange(sim.stage.GetPrimAtPath(cfg.prim_path))
        if prim.GetName().endswith(("_finger_left_link", "_finger_right_link")) and prim.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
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
    capture = GenericCapture(sim, robot, books, args.output_dir, 30, color_reader=capture_colors)
    report = {
        "success": False,
        "task_name": args.task,
        "task": TASKS[args.task]["title"],
        "scene": metadata,
        "robot": "Manmaru YOR (YOR + 2x reBot B601-DM)",
        "limitations": [
            f"finger force {FINGER_FORCE} N (URDF 8 N) and pad friction {PAD_FRICTION}",
            "base hovers 3 mm and follows root velocity commands; wheels are animated, not loaded",
            "robot gravity disabled",
            "self collisions disabled",
            "lift joint added to the official fixed mast model",
            *(
                ["BookFinger STL replaces all four fingers; it collides as its plate box and blade convex hull"]
                if spatula
                else []
            ),
        ],
        "phases": {},
    }
    step, max_base_error = 0, 0.0
    book_track = {name: [] for name in book_names}
    targets = q.clone()
    fingers = {side: OPEN for side in ARM_JOINTS}

    def book_position(name):
        return books[name].data.root_link_pose_w.torch[0].numpy()

    try:
        with torch.inference_mode():
            for number, segment in enumerate(segments):
                start_base = np.asarray(segments[max(0, number - 1)].base, dtype=float)
                start_lift = float(targets[0, index[LIFT_JOINTS[0]]])
                start_fingers = dict(fingers)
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
                        root_velocity=torch.tensor([[*linear, *(-4.0 * tilt)]], dtype=torch.float32)
                    )
                    targets[0, index[LIFT_JOINTS[0]]] = start_lift + (segment.lift - start_lift) * s
                    for side, path in segment.arms.items():
                        position = s * (len(path) - 1)
                        k = min(int(position), len(path) - 2)
                        joint = path[k] + (path[k + 1] - path[k]) * (position - k)
                        for name, value in zip(ARM_JOINTS[side], joint):
                            targets[0, index[name]] = float(value)
                    for side, goal in segment.fingers.items():
                        fingers[side] = start_fingers[side] + (goal - start_fingers[side]) * s
                        for name, sign in zip(FINGER_JOINTS[side], (1, -1)):
                            targets[0, index[name]] = sign * fingers[side]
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
                        for name in book_names:
                            book_track[name].append([step * dt, *book_position(name)[:3].tolist()])
                arm_tracking = {
                    side: float(
                        (
                            robot.data.joint_pos.torch[0, [index[n] for n in names]]
                            - targets[0, [index[n] for n in names]]
                        )
                        .abs()
                        .max()
                    )
                    for side, names in ARM_JOINTS.items()
                }
                finger_q = {
                    side: [round(float(robot.data.joint_pos.torch[0, index[n]]), 4) for n in FINGER_JOINTS[side]]
                    for side in ARM_JOINTS
                }
                report["phases"][segment.phase] = {
                    "end_time": step * dt,
                    "base_goal": list(segment.base),
                    "lift": segment.lift,
                    "base": robot.data.root_link_pose_w.torch[0, :3].tolist(),
                    "books": {name: book_position(name).tolist() for name in book_names},
                    "arm_tracking_rad": arm_tracking,
                    "finger_q": finger_q,
                }
                summary = " ".join(f"{name}={np.round(book_position(name)[:3], 3).tolist()}" for name in book_names)
                print(
                    f"[manmaru] {segment.phase}: t={step * dt:.1f}s {summary} "
                    f"arm_err={ {k: round(v, 3) for k, v in arm_tracking.items()} } fingers={finger_q}",
                    flush=True,
                )
                if segment.phase == args.stop_after:
                    break
        assert args.stop_after is None, f"Stopped after {args.stop_after} for debugging."
        final = {name: book_position(name) for name in book_names}
        upright = {name: float(Rotation.from_quat(pose[3:7]).apply([0, 0, 1])[2]) for name, pose in final.items()}
        lifted = {name: float(np.array(track)[:, 3].max() - track[0][3]) for name, track in book_track.items()}
        checks = task_checks(args.task, final, upright, lifted, book_track)
        checks["base_tracking_under_5cm"] = max_base_error < 0.05
        report.update(
            success=all(checks.values()),
            checks=checks,
            final_book_poses={name: pose.tolist() for name, pose in final.items()},
            book_up_axis_z=upright,
            book_lift_m=lifted,
            max_base_error_m=max_base_error,
        )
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

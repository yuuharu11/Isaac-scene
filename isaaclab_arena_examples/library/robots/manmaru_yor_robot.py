# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build and configure Manmaru YOR (YOR swerve base, lift and two reBot B601 arms) for the library demo.

The official model v1.0 is downloaded separately from Manmaru AI; this module only patches a local copy:

* the fixed arm mounting plate becomes the prismatic ``lift_joint`` (0-0.60 m, YOR shoulder 0.63-1.23 m),
* each 3 inch MAXSwerve wheel receives a cylinder collider so the base can touch the floor,
* finger mimic tags are removed; both fingers are commanded explicitly,
* visuals whose meshes are missing from the official release are dropped,
* about 1300 visual meshes are baked into one decimated OBJ per moving body and material
  (needs ``pip install trimesh fast_simplification``).

Convert once inside Isaac Sim::

    python -m isaaclab_arena_examples.library.robots.manmaru_yor_robot --headless
"""

import argparse
import os
import xml.etree.ElementTree as ET
from pathlib import Path

ASSET_ROOT = Path(os.environ.get("MANMARU_YOR_ROOT", Path.home() / "assets" / "manmaru_yor"))
SOURCE_URDF = ASSET_ROOT / "src" / "model_v1" / "manmaru_v1.0.urdf"
PATCHED_URDF = ASSET_ROOT / "urdf" / "manmaru_yor_lift.urdf"
USD_DIR = ASSET_ROOT / "usd"
ROBOT_NAME = "manmaru_yor"

LIFT_JOINTS = ("lift_joint",)
LIFT_RANGE = (0.0, 0.60)
LEFT_ARM_JOINTS = tuple(f"left_joint{i}" for i in range(1, 7))
RIGHT_ARM_JOINTS = tuple(f"right_joint{i}" for i in range(1, 7))
FINGER_JOINTS = {
    "left": ("left_finger_left", "left_finger_right"),
    "right": ("right_finger_left", "right_finger_right"),
}
WHEEL_JOINTS = tuple(f"{c}_wheel_joint" for c in ("front_left", "front_right", "rear_left", "rear_right"))
STEERING_JOINTS = tuple(f"{c}_steering_joint" for c in ("front_left", "front_right", "rear_left", "rear_right"))
TORSO_BODY = "mounting_plate"
# The gripper base and tool frames are merged into link6 by the converter.
TCP_BODIES = {"left": "left_link6", "right": "right_link6"}
WHEEL_RADIUS = 0.0381
WHEEL_WIDTH = 0.0381
MAX_BAKED_FACES = 50000
# Ready pose: tool along +x, 0.45 m ahead of and level with the mounting plate, jaws opening horizontally.
# The right arm mirrors the left about the XZ plane (joints 1, 5 and 6 negated).
_LEFT_READY = (0.25, -2.04, -0.48, -1.55, 0.25, 0.79)
HOME_ARM_POSE = {
    **{f"left_joint{i}": v for i, v in enumerate(_LEFT_READY, 1)},
    **{f"right_joint{i}": -v if i in (1, 5, 6) else v for i, v in enumerate(_LEFT_READY, 1)},
}


FINGER_PAD = (0.05, 0.004, 0.032)
"""Finger pad collision box (approach length, thickness, height) in metres."""
FINGER_PAD_INNER = 0.0105
"""Distance of the pad's inner face from the jaw centre at zero finger travel, in metres."""
BOOKFINGER_STL = ASSET_ROOT / "bookfinger" / "BookFinger.stl"
"""BookFinger replacement finger (mm): a mounting plate on Z = 0 and a blade along +Z with its flat inner face at
the plate's +X edge, thinning from 8 mm at the plate to 2.5 mm for its last 26 mm."""
FINGER_ROOT_X = -0.0648
"""X of the reBot finger's root face in the finger frame, where a replacement finger bolts on."""
BOOKFINGER_PLATE = 0.0065
"""Thickness of the BookFinger mounting plate in metres."""


def patch_urdf(source=SOURCE_URDF, target=PATCHED_URDF):
    """Write the simulation URDF with a lift joint, wheel colliders and absolute mesh paths.

    Args:
        source: Official Manmaru YOR v1.0 URDF.
        target: Output path for the patched URDF.

    Returns:
        Path of the patched URDF.
    """
    assert source.is_file(), f"Download Manmaru YOR model v1.0 first: {source}"
    tree = ET.parse(source)
    robot = tree.getroot()
    dropped = []
    for link in robot.findall("link"):
        for element in [*link.findall("visual"), *link.findall("collision")]:
            mesh = element.find("geometry/mesh")
            if mesh is None:
                continue
            path = source.parent / mesh.get("filename")
            if path.is_file():
                mesh.set("filename", str(path))
            else:
                dropped.append(mesh.get("filename"))
                link.remove(element)
    joints = {joint.get("name"): joint for joint in robot.findall("joint")}
    lift = joints["mounting_plate_fixed"]
    lift.set("name", LIFT_JOINTS[0])
    lift.set("type", "prismatic")
    ET.SubElement(lift, "axis", xyz="0 0 1")
    ET.SubElement(lift, "limit", lower=str(LIFT_RANGE[0]), upper=str(LIFT_RANGE[1]), effort="2000", velocity="0.3")
    for name in (name for pair in FINGER_JOINTS.values() for name in pair):
        mimic = joints[name].find("mimic")
        if mimic is not None:
            joints[name].remove(mimic)
    links = {link.get("name"): link for link in robot.findall("link")}
    for name in WHEEL_JOINTS:
        wheel = links[joints[name].find("child").get("link")]
        # The wheel link's Z axis is the axle, matching the URDF cylinder axis.
        collision = ET.SubElement(wheel, "collision")
        ET.SubElement(collision, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(
            ET.SubElement(collision, "geometry"), "cylinder", radius=str(WHEEL_RADIUS), length=str(WHEEL_WIDTH)
        )
    assert len(set(dropped)) <= 2, f"Unexpected missing meshes: {sorted(set(dropped))}"
    assert finger_pads(robot) == 4, "Expected four finger collision meshes."
    _bake_visuals(robot, target.parent / "meshes")
    # The official mast is a fixed 70 mm column; show the telescoping inner stage under the raised plate.
    stage = ET.SubElement(links[TORSO_BODY], "visual", name="lift_inner_stage")
    ET.SubElement(stage, "origin", xyz=f"0 0 {-LIFT_RANGE[1] / 2}", rpy="0 0 0")
    ET.SubElement(ET.SubElement(stage, "geometry"), "box", size=f"0.06 0.06 {LIFT_RANGE[1]}")
    ET.SubElement(stage, "material", name="lift_dark")
    target.parent.mkdir(parents=True, exist_ok=True)
    tree.write(target, encoding="utf-8", xml_declaration=True)
    print(f"[manmaru] patched {target}; dropped visuals without meshes: {sorted(set(dropped))}", flush=True)
    return target


def finger_pads(robot):
    """Replace each finger's convex collision mesh with a thin box on the distal pad, in place.

    The convex hull of the official finger mesh spans its carriage, which crosses the jaw centre
    and wedges against a grasped object instead of squeezing it. The box covers only the inner pad.

    Args:
        robot: Root element of the URDF tree.

    Returns:
        Number of finger collisions replaced.
    """
    replaced = 0
    for link in robot.findall("link"):
        for collision in link.findall("collision"):
            mesh = collision.find("geometry/mesh")
            if mesh is None or not mesh.get("filename", "").endswith(("left_finger.stl", "right_finger.stl")):
                continue
            # Finger frame: x is the approach axis (tip at 0), y the stroke axis; right_finger mirrors y.
            side = 1.0 if mesh.get("filename").endswith("left_finger.stl") else -1.0
            length, thickness, height = FINGER_PAD
            collision.find("origin").set("xyz", f"{-length / 2} {side * (FINGER_PAD_INNER + thickness / 2)} 0")
            geometry = collision.find("geometry")
            geometry.remove(mesh)
            ET.SubElement(geometry, "box", size=f"{length} {thickness} {height}")
            replaced += 1
    return replaced


def _origin(element):
    """Return the 4x4 transform of a URDF origin element (identity when absent)."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    matrix = np.eye(4)
    if element is not None:
        matrix[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in element.get("rpy", "0 0 0").split()]).as_matrix()
        matrix[:3, 3] = [float(v) for v in element.get("xyz", "0 0 0").split()]
    return matrix


def _bake_visuals(robot, mesh_dir):
    """Merge mesh visuals rigidly attached to each movable body into one mesh per material.

    The official model has about 1300 visual meshes, mostly MAXSwerve hardware, which makes USD import
    very slow. Collisions and inertials are left untouched.

    Args:
        robot: Parsed URDF root, modified in place.
        mesh_dir: Directory for the baked OBJ files.
    """
    import numpy as np
    import trimesh

    parent_joint = {joint.find("child").get("link"): joint for joint in robot.findall("joint")}
    links = {link.get("name"): link for link in robot.findall("link")}

    def anchor(name):
        transform = np.eye(4)
        while name in parent_joint and parent_joint[name].get("type") == "fixed":
            joint = parent_joint[name]
            transform = _origin(joint.find("origin")) @ transform
            name = joint.find("parent").get("link")
        return name, transform

    groups = {}
    for name, link in links.items():
        body, transform = anchor(name)
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue
            material = visual.find("material")
            key = (body, material.get("name") if material is not None else "default")
            loaded = trimesh.load(mesh.get("filename"), force="mesh", process=False)
            scale = np.diag([*[float(v) for v in mesh.get("scale", "1 1 1").split()], 1.0])
            loaded.apply_transform(transform @ _origin(visual.find("origin")) @ scale)
            groups.setdefault(key, []).append(loaded)
            link.remove(visual)
    mesh_dir.mkdir(parents=True, exist_ok=True)
    faces = [0, 0]
    for (body, material), meshes in groups.items():
        path = mesh_dir / f"{body}__{material}.obj"
        merged = trimesh.util.concatenate(meshes)
        faces[0] += len(merged.faces)
        if len(merged.faces) > MAX_BAKED_FACES:
            # CAD exports are tessellated far beyond what rendering needs (23M faces on the chassis).
            merged = merged.simplify_quadric_decimation(face_count=MAX_BAKED_FACES)
        faces[1] += len(merged.faces)
        merged.export(path)
        visual = ET.SubElement(links[body], "visual", name=f"{body}__{material}")
        ET.SubElement(visual, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(ET.SubElement(visual, "geometry"), "mesh", filename=str(path))
        if material != "default":
            ET.SubElement(visual, "material", name=material)
    print(
        f"[manmaru] baked {sum(map(len, groups.values()))} visuals into {len(groups)} meshes, "
        f"{faces[0]} -> {faces[1]} faces",
        flush=True,
    )


def convert_usd(urdf=PATCHED_URDF, usd_dir=USD_DIR):
    """Convert the patched URDF to USD; must run inside a started SimulationApp.

    Args:
        urdf: Patched URDF from patch_urdf.
        usd_dir: Output directory.

    Returns:
        Path of the generated USD.
    """
    import shutil

    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

    # The importer writes to "<stem>_1" when the output exists, which usd_path would not pick up.
    shutil.rmtree(Path(usd_dir) / Path(urdf).stem, ignore_errors=True)
    cfg = UrdfConverterCfg(
        asset_path=str(urdf),
        usd_dir=str(usd_dir),
        fix_base=False,
        merge_fixed_joints=True,
        self_collision=False,
        collision_type="Convex Hull",
        force_usd_conversion=True,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=None, damping=None)
        ),
    )
    path = Path(UrdfConverter(cfg).usd_path)
    _strip_newton_root(path.parent / "payloads" / "Physics" / "physics.usda")
    return path


def _strip_newton_root(physics_layer):
    """Remove NewtonArticulationRootAPI, which fix_root_link leaves behind as a second articulation root under PhysX."""
    from pxr import Sdf

    layer = Sdf.Layer.FindOrOpen(str(physics_layer))
    assert layer is not None, f"Missing physics layer: {physics_layer}"
    removed = []

    def visit(path):
        spec = layer.GetPrimAtPath(path)
        if spec is None:
            return
        schemas = spec.GetInfo("apiSchemas")
        if "NewtonArticulationRootAPI" in schemas.prependedItems:
            schemas.prependedItems = [item for item in schemas.prependedItems if item != "NewtonArticulationRootAPI"]
            spec.SetInfo("apiSchemas", schemas)
            removed.append(str(path))

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    layer.Save()
    print(f"[manmaru] removed NewtonArticulationRootAPI from {removed}", flush=True)


def usd_path():
    """Return the converted USD path, overridable with MANMARU_YOR_USD."""
    default = next(iter(sorted(USD_DIR.glob(f"**/{ROBOT_NAME}*.usd*"))), USD_DIR / ROBOT_NAME / f"{ROBOT_NAME}.usda")
    return Path(os.environ.get("MANMARU_YOR_USD", default))


def bookfinger_mesh():
    """Return the BookFinger mesh in the frame of a left finger: vertices (metres) and triangle indices.

    The plate covers the finger's root face and the flat inner face lies on the finger's inner face (Y = 0), so
    the blade tip ends 11 mm past the original fingertip.
    """
    import numpy as np
    import trimesh

    mesh = trimesh.load(BOOKFINGER_STL)
    (x_min, y_min, _), (x_max, y_max, _) = mesh.bounds
    v = mesh.vertices
    vertices = 0.001 * np.stack((v[:, 2], x_max - v[:, 0], v[:, 1] - (y_min + y_max) / 2), axis=1)
    vertices[:, 0] += FINGER_ROOT_X
    return vertices, np.asarray(mesh.faces)


def add_bookfingers(stage, robot_path, side):
    """Replace both fingers of one gripper with BookFingers; call after spawning and before reset.

    The original finger visual is hidden and its pad collider disabled. The BookFinger renders from the STL and
    collides as its plate box plus the convex hull of its blade, as part of the finger body (so it inherits the
    finger physics material). Closed, the two blades form a 5 mm paddle; opened, they slide in beside a book.

    Args:
        stage: USD stage holding the spawned robot.
        robot_path: Prim path of the spawned robot.
        side: "right" or "left" gripper.

    Returns:
        Prim paths of the BookFinger visuals.
    """
    import numpy as np
    import trimesh

    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, Vt

    vertices, faces = bookfinger_mesh()
    blade = trimesh.convex.convex_hull(vertices[vertices[:, 0] > FINGER_ROOT_X + BOOKFINGER_PLATE + 1e-4])
    plate = vertices[vertices[:, 0] <= FINGER_ROOT_X + BOOKFINGER_PLATE + 1e-4]
    paths = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(robot_path)):
        name = prim.GetName()
        finger = name.removeprefix(f"{side}_finger_").removesuffix("_link")
        if not name.startswith(f"{side}_finger_") or finger not in ("left", "right"):
            continue
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        for child in prim.GetChildren():
            if child.GetName().endswith("__gripper_finger_black"):
                UsdGeom.Imageable(child).MakeInvisible()
            elif child.IsA(UsdGeom.Cube) and child.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(child).CreateCollisionEnabledAttr(False)
        # The right finger mirrors the left one: a half turn about the approach axis keeps the mesh handedness.
        flip = np.array([1.0, 1.0, 1.0]) if finger == "left" else np.array([1.0, -1.0, -1.0])

        def mesh_prim(path, points, triangles):
            mesh = UsdGeom.Mesh.Define(stage, path)
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((points * flip).astype(np.float32)))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(triangles)))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(np.asarray(triangles).reshape(-1).tolist()))
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            return mesh

        path = f"{prim.GetPath()}/BookFinger"
        visual = mesh_prim(path, vertices, faces)
        visual.CreateDisplayColorPrimvar().Set([Gf.Vec3f(0.92, 0.92, 0.89)])
        colliders = [mesh_prim(f"{path}Blade", np.asarray(blade.vertices), blade.faces)]
        UsdPhysics.MeshCollisionAPI.Apply(colliders[0].GetPrim()).CreateApproximationAttr("convexHull")
        lo, hi = plate.min(axis=0) * flip, plate.max(axis=0) * flip
        box = UsdGeom.Cube.Define(stage, f"{path}Plate")
        box.CreateSizeAttr(1.0)
        box.AddTranslateOp().Set(Gf.Vec3d(*((lo + hi) / 2)))
        box.AddScaleOp().Set(Gf.Vec3f(*np.abs(hi - lo)))
        colliders.append(box)
        for collider in colliders:
            UsdGeom.Imageable(collider).MakeInvisible()
            UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
            physx = PhysxSchema.PhysxCollisionAPI.Apply(collider.GetPrim())
            physx.CreateContactOffsetAttr(0.001)
            physx.CreateRestOffsetAttr(0.0)
        paths.append(path)
    assert len(paths) == 2, f"Expected two {side} finger bodies, found {paths}"
    return paths


def capture_colors(prim, mesh, cache):
    """Return per-vertex display colors for GenericCapture, reading the importer's URDF materials.

    The URDF importer stores each URDF rgba as a linear diffuseColor on the Material and connects the
    PreviewSurface to it; this restores the authored sRGB value. Other prims use the default reader.
    """
    import numpy as np

    from pxr import UsdShade

    from isaaclab_arena_examples.library.common.usd_geometry import _vertex_colors

    material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    value = material.GetInput("diffuseColor").Get() if material and material.GetInput("diffuseColor") else None
    if value is None:
        return _vertex_colors(prim, mesh, cache)
    linear = np.asarray(value, dtype=np.float32)
    srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * np.power(linear, 1 / 2.4) - 0.055)
    return np.broadcast_to(srgb, mesh.vertices.shape).copy()


def make_manmaru_yor_cfg(prim_path="/World/Manmaru", position=(0.0, 0.0, 0.0)):
    """Return a fixed-chassis Manmaru YOR config with gravity and self collisions disabled, like the S1 config.

    Args:
        prim_path: Robot articulation path.
        position: Chassis origin (floor level) in metres.

    Returns:
        Configuration using the locally converted USD.
    """
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg

    asset = usd_path()
    assert asset.is_file(), f"Convert Manmaru YOR first (robots/manmaru_yor_robot.py): {asset}"
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(asset),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                fix_root_link=True,
                enabled_self_collisions=False,
                solver_position_iteration_count=32,
                solver_velocity_iteration_count=8,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=position, joint_pos={"lift_joint": 0.25, **HOME_ARM_POSE}),
        actuators={
            "lift": ImplicitActuatorCfg(joint_names_expr=["lift_joint"], stiffness=200000.0, damping=5000.0),
            "arms": ImplicitActuatorCfg(joint_names_expr=["(left|right)_joint[1-6]"], stiffness=3000.0, damping=150.0),
            "fingers": ImplicitActuatorCfg(joint_names_expr=[".*_finger_.*"], stiffness=2000.0, damping=50.0),
            "steering": ImplicitActuatorCfg(joint_names_expr=[".*_steering_joint"], stiffness=500.0, damping=20.0),
            "wheels": ImplicitActuatorCfg(joint_names_expr=[".*_wheel_joint"], stiffness=0.0, damping=20.0),
        },
    )


def main():
    """Patch the official URDF and convert it to USD under MANMARU_YOR_ROOT."""
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repatch", action="store_true", help="Rebuild the patched URDF and baked meshes.")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    urdf = patch_urdf() if args.repatch or not PATCHED_URDF.is_file() else PATCHED_URDF
    app = AppLauncher(args).app
    try:
        print(f"[manmaru] usd {convert_usd(urdf)}", flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    main()

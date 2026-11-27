"""The BrainCo Revo 3 robot hand (right): read its URDF, compute where every part is
for given joint angles, and build it in Blender.

URDF in short: a robot is a tree of rigid parts ("links") connected by "joints".
Each joint says where the child link is attached on its parent (a fixed offset)
and, if it is "revolute", the axis it turns around and its limits (radians).

Forward kinematics = given the joint angles, find the pose of every link in the
hand frame. Walk the tree from the root, and for every joint:

    T_hand_child = T_hand_parent @ T_origin @ rotation(axis, angle)

i.e. "start from the parent, move to where the joint is attached, turn by the
joint angle". Everything after a joint (the rest of the finger) moves with it.

Hand frame = frame of right_hand_base_link (the wrist flange), checked on the meshes:
    z  from the wrist towards the fingertips
    y  across the palm, towards the index finger (the little finger is at -y)
    x  out of the palm, on the side the fingers close towards (where the object goes)
Units are metres, both in the URDF and in the STL meshes.

The 21 joints of the Revo 3: four per finger and five for the thumb.
    MPR  spreads the finger sideways (like opening the fingers into a fan)
    MCP  bends the finger at its base
    PIP  bends the middle joint
    DIP  bends the last joint, near the fingertip
    thumb: CMP and CMR (two rotations at the base of the thumb), then MCP, PIP, DIP
"""

import xml.etree.ElementTree as ET  # XML parser from the Python standard library
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HAND_URDF = Path("~/data/hands/brainco-description/revo3_system/urdf/revo3_right.urdf").expanduser()


# ----------------------------------------------------------------------------
# The hand model, as read from the URDF
# ----------------------------------------------------------------------------

@dataclass
class Joint:
    name: str
    type: str           # "revolute" (turns) or "fixed" (rigidly attached)
    parent: str         # name of the parent link
    child: str          # name of the child link
    origin: np.ndarray  # 4x4: where the child is attached, in the parent frame (angle = 0)
    axis: np.ndarray    # unit vector the joint turns around, in the child frame
    lower: float        # limits in radians (0 for fixed joints)
    upper: float


@dataclass
class Visual:
    link: str           # the link this mesh belongs to: it moves with that link
    mesh_path: Path
    material: str       # material name from the URDF, e.g. "right_revo3_aluminum"
    rgba: tuple         # its colour, 4 numbers in 0-1
    origin: np.ndarray  # 4x4: where the mesh sits in the link frame


@dataclass
class HandModel:
    root: str           # the link at the top of the tree (it has no parent)
    joints: list        # all joints, parents always before their children
    visuals: list       # all meshes to draw

    def revolute_joints(self):
        """The joints that move: 21 for the Revo 3."""
        return [j for j in self.joints if j.type == "revolute"]


# ----------------------------------------------------------------------------
# Small rotation helpers
# ----------------------------------------------------------------------------

def axis_angle_to_matrix(axis, angle):
    """3x3 rotation by `angle` radians around the unit vector `axis` (Rodrigues' formula).

    K is the "cross product matrix" of the axis (K @ v == cross(axis, v)):
        R = I + sin(angle) K + (1 - cos(angle)) K @ K
    """
    x, y, z = axis
    K = np.array([[0.0, -z, y],
                  [z, 0.0, -x],
                  [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def rpy_to_matrix(roll, pitch, yaw):
    """3x3 rotation from URDF roll/pitch/yaw: first roll around x, then pitch around y,
    then yaw around z (all around the fixed parent axes)."""
    Rx = axis_angle_to_matrix([1.0, 0.0, 0.0], roll)
    Ry = axis_angle_to_matrix([0.0, 1.0, 0.0], pitch)
    Rz = axis_angle_to_matrix([0.0, 0.0, 1.0], yaw)
    return Rz @ Ry @ Rx


def read_origin(element):
    """4x4 pose from a URDF <origin xyz="..." rpy="..."/> tag. A missing tag means identity."""
    T = np.eye(4)
    origin = element.find("origin")
    if origin is not None:
        T[:3, :3] = rpy_to_matrix(*map(float, origin.get("rpy", "0 0 0").split()))
        T[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
    return T


# ----------------------------------------------------------------------------
# Reading the URDF
# ----------------------------------------------------------------------------

def load_hand(urdf_path=HAND_URDF):
    """Read the URDF into a HandModel (pure Python + numpy, no Blender)."""
    robot = ET.parse(urdf_path).getroot()

    # Colours are declared once at the top of the file, by name.
    colours = {m.get("name"): tuple(float(v) for v in m.find("color").get("rgba").split())
               for m in robot.findall("material") if m.find("color") is not None}

    visuals = []
    for link in robot.findall("link"):
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue  # boxes, cylinders...: the Revo 3 has none
            # Mesh paths are relative to the folder of the URDF file.
            mesh_path = (Path(urdf_path).parent / mesh.get("filename")).resolve()
            if mesh_path.suffix.lower() != ".stl":
                # The only non-STL part is the small LED screen on the back of the
                # palm (.dae, a format Blender 5 can no longer import). Cosmetic: skip it.
                print(f"hand: skipping {mesh_path.name} (not an STL)")
                continue
            if mesh.get("scale") is not None:
                raise ValueError(f"{mesh_path.name}: scaled meshes are not supported")
            material = visual.find("material").get("name")
            visuals.append(Visual(link=link.get("name"), mesh_path=mesh_path, material=material,
                                  rgba=colours.get(material, (0.7, 0.7, 0.7, 1.0)),
                                  origin=read_origin(visual)))

    joints = []
    for joint in robot.findall("joint"):
        if joint.find("mimic") is not None:
            raise ValueError(f"{joint.get('name')}: mimic joints are not supported")
        axis = joint.find("axis")
        axis = np.array([float(v) for v in axis.get("xyz").split()]) if axis is not None else np.array([1.0, 0.0, 0.0])
        limit = joint.find("limit")
        joints.append(Joint(
            name=joint.get("name"),
            type=joint.get("type"),
            parent=joint.find("parent").get("link"),
            child=joint.find("child").get("link"),
            origin=read_origin(joint),
            axis=axis / np.linalg.norm(axis),
            lower=float(limit.get("lower", 0)) if limit is not None else 0.0,
            upper=float(limit.get("upper", 0)) if limit is not None else 0.0,
        ))
        if joints[-1].type not in ("revolute", "fixed"):
            raise ValueError(f"{joints[-1].name}: joint type {joints[-1].type} is not supported")

    # The root is the only link that is nobody's child.
    children = {j.child for j in joints}
    roots = [link.get("name") for link in robot.findall("link") if link.get("name") not in children]
    if len(roots) != 1:
        raise ValueError(f"expected one root link, found {roots}")

    return HandModel(root=roots[0], joints=tree_order(joints, roots[0]), visuals=visuals)


def tree_order(joints, root):
    """Sort joints so that every joint comes after the joint of its parent link.

    Forward kinematics needs this: to place a link we must already know where its
    parent is. We go down the tree level by level, starting from the root.
    """
    ordered, known_links = [], {root}
    remaining = list(joints)
    while remaining:
        ready = [j for j in remaining if j.parent in known_links]
        if not ready:
            raise ValueError("the joints do not form a tree")
        ordered += ready
        known_links |= {j.child for j in ready}
        remaining = [j for j in remaining if j not in ready]
    return ordered


# ----------------------------------------------------------------------------
# Forward kinematics
# ----------------------------------------------------------------------------

def forward_kinematics(model, angles):
    """Pose of every link in the hand frame, for the given joint angles.

    angles: dict joint name -> angle in radians. Joints not listed stay at 0.
    Returns a dict link name -> 4x4 matrix T_hand_link.
    """
    unknown = set(angles) - {j.name for j in model.revolute_joints()}
    if unknown:
        raise ValueError(f"unknown joints: {sorted(unknown)}")

    poses = {model.root: np.eye(4)}  # the root defines the hand frame
    for joint in model.joints:  # parents before children (see tree_order)
        T = poses[joint.parent] @ joint.origin
        if joint.type == "revolute":
            turn = np.eye(4)
            turn[:3, :3] = axis_angle_to_matrix(joint.axis, angles.get(joint.name, 0.0))
            T = T @ turn
        poses[joint.child] = T
    return poses


def limits(model):
    """Joint names and their limits, as arrays (same order as model.revolute_joints())."""
    joints = model.revolute_joints()
    return ([j.name for j in joints],
            np.array([j.lower for j in joints]),
            np.array([j.upper for j in joints]))


# ----------------------------------------------------------------------------
# Blender
# ----------------------------------------------------------------------------

def build_in_blender(model, pass_index=0):
    """Import every mesh of the hand into the current Blender scene.

    Returns a list of (visual, blender_object) pairs, to be placed with pose_in_blender().
    pass_index: the id written in the object-index pass (to make a hand mask later).
    """
    import bpy  # imported here so the rest of this file works without Blender

    materials = {}
    parts = []
    for visual in model.visuals:
        bpy.ops.wm.stl_import(filepath=str(visual.mesh_path))
        obj = bpy.context.selected_objects[0]  # the importer selects what it created
        obj.name = f"hand_{visual.mesh_path.stem}"
        obj.pass_index = pass_index

        # STL files have no "smooth" information: without this, every one of the
        # 240k triangles would be shaded flat and the hand would look faceted.
        # Smooth everything, then keep edges sharper than 30 degrees sharp.
        obj.data.shade_smooth()
        obj.data.set_sharp_from_angle(angle=np.radians(30))

        if visual.material not in materials:
            materials[visual.material] = make_material(visual.material, visual.rgba)
        obj.data.materials.append(materials[visual.material])
        parts.append((visual, obj))
    return parts


def make_material(name, rgba):
    """A simple Blender material: the URDF colour; metal for the aluminium parts."""
    import bpy

    material = bpy.data.materials.new(name)
    bsdf = material.node_tree.nodes["Principled BSDF"]  # created by default with the material
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Metallic"].default_value = 1.0 if "aluminum" in name else 0.0
    bsdf.inputs["Roughness"].default_value = 0.35 if "aluminum" in name else 0.6
    return material


def pose_in_blender(parts, link_poses, T_world_hand=np.eye(4)):
    """Move every imported mesh to where forward kinematics says its link is.

    T_world_hand: where the hand frame is in the Blender world (identity = at the origin).
    """
    from mathutils import Matrix

    for visual, obj in parts:
        T_world_part = T_world_hand @ link_poses[visual.link] @ visual.origin
        obj.matrix_world = Matrix(T_world_part.tolist())

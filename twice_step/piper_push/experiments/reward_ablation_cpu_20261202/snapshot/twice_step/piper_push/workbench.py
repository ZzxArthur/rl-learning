"""Two adjoining fixed tables and a desktop mounting plate in the robot base frame."""

from pathlib import Path

import mujoco
import numpy as np


TABLE_LENGTH_M = 1.60
TABLE_DEPTH_M = 0.60
TABLE_HEIGHT_M = 0.735
TABLETOP_Z_M = -0.012  # The 12 mm fixture sits between the tabletop and the base at Z=0.
# Photo-based estimates until the individual details are measured.
BOARD_THICKNESS_M = 0.020
CORNER_RADIUS_M = 0.030
EDGE_BEVEL_M = 0.001


def _add_board_mesh(spec):
    """Create a convex board with rounded plan corners and a small edge bevel."""
    vertices = []
    # Each ring travels counterclockwise, starting at the outermost +X edge.
    rings = [
        (-BOARD_THICKNESS_M, EDGE_BEVEL_M),
        (-BOARD_THICKNESS_M + EDGE_BEVEL_M, 0.0),
        (-EDGE_BEVEL_M, 0.0),
        (0.0, EDGE_BEVEL_M),
    ]
    for z, inset in rings:
        for corner, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            angles = np.linspace(corner * np.pi / 2, (corner + 1) * np.pi / 2, 9)
            x = sx * (TABLE_DEPTH_M / 2 - CORNER_RADIUS_M)
            y = sy * (TABLE_LENGTH_M / 2 - CORNER_RADIUS_M)
            radius = CORNER_RADIUS_M - inset
            vertices.extend((x + radius * np.cos(a), y + radius * np.sin(a), z) for a in angles)

    count = len(vertices) // len(rings)
    last = len(vertices) - count
    faces = []
    for i in range(1, count - 1):
        faces.extend(((0, i + 1, i), (last, last + i, last + i + 1)))
    for ring in range(len(rings) - 1):
        for i in range(count):
            a = ring * count + i
            b = ring * count + (i + 1) % count
            faces.extend(((a, b, b + count), (a, b + count, a + count)))

    vertices = np.array(vertices)
    faces = np.array(faces, dtype=np.int32).ravel()
    uv = vertices[:, [1, 0]] / [TABLE_LENGTH_M, TABLE_DEPTH_M] + 0.5
    spec.add_mesh(name="rounded_desk_board", uservert=vertices.ravel(), userface=faces,
                  usertexcoord=uv.ravel(), userfacetexcoord=faces)


def _add_wood_finish(spec):
    """Generate a light oak-like grain along the long side in local UV coordinates."""
    height, width = 256, 512
    v, u = np.mgrid[0:height, 0:width] / np.array([height, width])[:, None, None]
    width_variation = 0.008 * np.sin(2 * np.pi * (u + 1.6 * v))
    width_variation += 0.004 * np.sin(2 * np.pi * (2 * u - 0.7 * v))
    rings = np.sin(2 * np.pi * (37 * (v + width_variation) + 1.2 * np.sin(7 * v)))
    rng = np.random.default_rng(17)
    fibers = rng.normal(size=(height, 1)) + 0.4 * rng.normal(size=(height, width))
    tint = 1.0 + 0.018 * rings + 0.018 * fibers - 0.065 * np.maximum(rings, 0) ** 5
    pixels = np.clip(tint[..., None] * [162, 135, 89], 0, 255).astype(np.uint8)
    spec.add_texture(name="desk_wood_grain", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     height=height, width=width, nchannel=3, data=pixels.ravel())
    material = spec.add_material(name="desk_oak", specular=0.02, shininess=0.18)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "desk_wood_grain"


def add_workbench(spec, *, base_to_front_m, base_to_left_m, inward_yaw_deg, friction, solref, solimp):
    """Place the tables using base-center distances to the front and left outer edges."""
    floor = spec.geom("floor")
    floor.pos = [0, 0, TABLETOP_Z_M - TABLE_HEIGHT_M]
    floor.material = ""
    floor.rgba = [0.53, 0.53, 0.51, 1]

    _add_board_mesh(spec)
    _add_wood_finish(spec)
    spec.add_material(name="desk_white_steel", rgba=[0.88, 0.88, 0.86, 1],
                      specular=0.22, shininess=0.25)
    yaw = np.deg2rad(inward_yaw_deg)
    half_yaw = yaw / 2
    # The STL's long axis follows the front edge and its bottom is at local z=0.
    mesh_file = Path(__file__).resolve().parent / "assets/desktop_mount.stl"
    spec.add_mesh(name="piper_desktop_mount", file=str(mesh_file), scale=[0.001] * 3)
    plate_half_yaw = (yaw - np.pi / 2) / 2
    spec.worldbody.add_geom(name="desktop_mount", type=mujoco.mjtGeom.mjGEOM_MESH,
                            meshname="piper_desktop_mount", pos=[0, 0, TABLETOP_Z_M],
                            quat=[np.cos(plate_half_yaw), 0, 0, np.sin(plate_half_yaw)],
                            rgba=[0.055, 0.059, 0.065, 1], friction=friction, solref=solref, solimp=solimp)
    # Facing the desks, their inward direction is local +X and left is local +Y.
    local_center = [TABLE_DEPTH_M - base_to_front_m, base_to_left_m - TABLE_LENGTH_M / 2]
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    assembly = spec.worldbody.add_body(name="workbench", pos=[*(rotation @ local_center), TABLETOP_Z_M],
                                       quat=[np.cos(half_yaw), 0, 0, np.sin(half_yaw)])
    for index, (name, sign) in enumerate((("tabletop", -1), ("tabletop_far", 1))):
        desk = assembly.add_body(name=f"desk_{index + 1}", pos=[sign * TABLE_DEPTH_M / 2, 0, 0])
        desk.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname="rounded_desk_board",
                      material="desk_oak", quat=[1, 0, 0, 0] if index == 0 else [0, 0, 0, 1],
                      friction=friction, solref=solref, solimp=solimp)

        # The frames follow the two independent white steel desks in the photo.
        tube_half = 0.018
        leg_x = TABLE_DEPTH_M / 2 - 0.040
        leg_y = TABLE_LENGTH_M / 2 - 0.040
        leg_half_height = (TABLE_HEIGHT_M - BOARD_THICKNESS_M) / 2
        frame = dict(type=mujoco.mjtGeom.mjGEOM_BOX, material="desk_white_steel")
        rail_height = -BOARD_THICKNESS_M - tube_half
        lower_rail_height = -TABLE_HEIGHT_M + 0.085
        for x in (-leg_x, leg_x):
            for y in (-leg_y, leg_y):
                desk.add_geom(pos=[x, y, -BOARD_THICKNESS_M - leg_half_height],
                              size=[tube_half, tube_half, leg_half_height], **frame)
            desk.add_geom(pos=[x, 0, rail_height], size=[tube_half, leg_y, tube_half], **frame)
        for y in (-leg_y, leg_y):
            for z in (rail_height, lower_rail_height):
                desk.add_geom(pos=[0, y, z], size=[leg_x, tube_half, tube_half], **frame)
        desk.add_geom(pos=[-sign * leg_x, 0, lower_rail_height],
                      size=[tube_half, leg_y, tube_half], **frame)


# 本文件主要代码由 AI 助手完成。

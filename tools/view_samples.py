"""Show a run of rendered samples in 3D with viser, to check poses, K and depth.

check_sample.py goes from 3D to the image: it projects the mesh onto the picture.
This script goes the other way, from the image to 3D: every pixel with a depth is
turned back into a 3D point ("back-projection"). Then everything is shown in the
object frame:
  * the object mesh, at the origin (grey, half transparent);
  * for each sample, the camera as a frustum (a small pyramid) showing its rgb
    image, placed with the saved pose;
  * for each sample, its back-projected depth points, coloured with the rgb.

If K, T_cam_obj and the depth unit are all right, the points from every camera
land exactly on the mesh surface. If not, you see it at once: e.g. depth in the
wrong unit -> a cloud 1000x too far; a wrong axis flip -> cameras looking away.

It also prints a number per sample: the distance from each point to the nearest
mesh surface (median and 99th percentile, in mm). Depth is saved rounded to 1 mm,
so the median should be well under 1 mm.

Usage:
    uv run python tools/view_samples.py ~/data/renders/test
then open http://localhost:8080 (from the laptop: ssh -L 8080:localhost:8080 chioggia).
Stop it with Ctrl+C.
"""

import argparse
import json
import time
from pathlib import Path

import bpy
import numpy as np
import viser
import viser.transforms as vtf
from mathutils import Vector
from mathutils.bvhtree import BVHTree  # Blender's fast "nearest point on a mesh" search
from PIL import Image

POINTS_CHECKED = 2000  # points per sample used for the distance numbers (a random subset)


def load_mesh(obj_path):
    """The object's triangles in the object frame: vertices (N, 3) and triangles (M, 3).

    Each row of `triangles` holds 3 indices into `vertices` (a common mesh format,
    and the one viser wants).
    """
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.usd_import(filepath=str(obj_path), import_cameras=False, import_lights=False)
    # "Evaluated" = after modifiers (e.g. subdivision), i.e. the geometry that was rendered.
    depsgraph = bpy.context.evaluated_depsgraph_get()

    all_vertices, all_triangles = [], []
    offset = 0  # the parts are concatenated, so each part's indices must be shifted
    for part in bpy.context.scene.objects:
        if part.type != "MESH":
            continue
        mesh = part.evaluated_get(depsgraph).to_mesh()
        mesh.calc_loop_triangles()  # Blender polygons can have 4+ sides: split them into triangles

        # foreach_get = fast bulk copy from Blender into a flat numpy array.
        vertices = np.empty(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", vertices)
        vertices = vertices.reshape(-1, 3)
        triangles = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
        mesh.loop_triangles.foreach_get("vertices", triangles)
        triangles = triangles.reshape(-1, 3)

        # Part frame -> object frame. Each part can be shifted and rotated.
        all_vertices.append(transform(np.array(part.matrix_world), vertices))
        all_triangles.append(triangles + offset)
        offset += len(vertices)
    return np.concatenate(all_vertices), np.concatenate(all_triangles)


def transform(T, points):
    """Apply a 4x4 pose T to an (N, 3) array of points: p' = R @ p + t for each row."""
    return points @ T[:3, :3].T + T[:3, 3]


def backproject(depth_m, K):
    """Pixels with a depth -> 3D points in the camera frame (OpenCV convention).

    Projection goes  u = fx * x / z + cx,  v = fy * y / z + cy.
    Solving for x and y, with z read from the depth image, gives the inverse:
                     x = (u - cx) * z / fx,  y = (v - cy) * z / fy.
    Returns the points (N, 3) and the pixel each one came from (rows, cols).
    """
    rows, cols = np.nonzero(depth_m > 0)  # 0 = no depth (background)
    z = depth_m[rows, cols]
    x = (cols - K[0, 2]) * z / K[0, 0]  # column index = u
    y = (rows - K[1, 2]) * z / K[1, 1]  # row index = v
    return np.stack([x, y, z], axis=1), rows, cols


def distances_to_mesh(points, bvh):
    """Distance (metres) from each point to the closest point on the mesh surface."""
    # find_nearest returns (location, normal, face index, distance): we keep the distance.
    return np.array([bvh.find_nearest(Vector(p))[3] for p in points])


def main():
    parser = argparse.ArgumentParser(description="Show a run of samples in 3D with viser.")
    parser.add_argument("run_dir", type=Path, help="folder containing the sample_XXXXXX folders")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    sample_dirs = sorted(args.run_dir.expanduser().glob("sample_*"))
    if not sample_dirs:
        raise SystemExit(f"no sample_* folders in {args.run_dir}")
    metas = [json.loads((d / "meta.json").read_text()) for d in sample_dirs]
    obj_path = metas[0]["obj_path"]
    if any(m["obj_path"] != obj_path for m in metas):
        raise SystemExit("the samples show different objects: one run must be one object")

    vertices, triangles = load_mesh(obj_path)
    # A BVH ("bounding volume hierarchy") is a tree of boxes around the triangles:
    # it finds the nearest triangle without testing all of them.
    bvh = BVHTree.FromPolygons(vertices.tolist(), triangles.tolist(), all_triangles=True)
    radius = np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0)) / 2  # sets sizes below

    # 127.0.0.1 = reachable only from this machine (and through the ssh tunnel),
    # not from the rest of the network: the workstation is shared.
    server = viser.ViserServer(host="127.0.0.1", port=args.port)
    # Names like "/object/mesh" build a tree: hiding "/object" hides its children too.
    server.scene.add_frame("/object", axes_length=radius, axes_radius=radius / 50)
    server.scene.add_mesh_simple("/object/mesh", vertices, triangles,
                                 color=(200, 200, 200), opacity=0.5)

    rng = np.random.default_rng(0)
    for sample_dir, meta in zip(sample_dirs, metas):
        K = np.array(meta["K"])
        T_cam_obj = np.array(meta["T_cam_obj"])
        # We want everything in the object frame, so we need the opposite pose:
        # T_obj_cam takes camera coordinates to object coordinates.
        T_obj_cam = np.linalg.inv(T_cam_obj)
        rgb = np.array(Image.open(sample_dir / "rgb.png").convert("RGB"))
        depth_m = np.array(Image.open(sample_dir / "depth.png")).astype(np.float64) / 1000  # mm -> m

        # Camera frustum. viser cameras use the OpenCV convention, like our poses,
        # so T_obj_cam can be used as it is. viser wants the rotation as a
        # quaternion (w, x, y, z): 4 numbers instead of a 3x3 matrix.
        height, width = depth_m.shape
        server.scene.add_camera_frustum(
            f"/{sample_dir.name}/camera",
            fov=2 * np.arctan(height / 2 / K[1, 1]),  # vertical field of view, radians
            aspect=width / height,
            scale=radius / 2,
            thickness=1.5, thickness_units="screen",  # lines 1.5 px wide at any zoom
            image=rgb,
            wxyz=vtf.SO3.from_matrix(T_obj_cam[:3, :3]).wxyz,
            position=T_obj_cam[:3, 3],
        )

        # Depth -> points in the camera frame -> points in the object frame.
        points_cam, rows, cols = backproject(depth_m, K)
        points_obj = transform(T_obj_cam, points_cam)
        # Size of one pixel at the object's distance: points as big as the pixels they came from.
        point_size = np.median(points_cam[:, 2]) / K[0, 0]
        server.scene.add_point_cloud(f"/{sample_dir.name}/points", points_obj,
                                     colors=rgb[rows, cols], point_size=point_size)

        subset = rng.choice(len(points_obj), min(POINTS_CHECKED, len(points_obj)), replace=False)
        dist_mm = distances_to_mesh(points_obj[subset], bvh) * 1000
        print(f"{sample_dir.name}: {len(points_obj)} points, distance to mesh "
              f"median {np.median(dist_mm):.2f} mm, 99th percentile {np.percentile(dist_mm, 99):.2f} mm")

    print(f"open http://localhost:{args.port}   (Ctrl+C to stop)")
    while True:  # the server runs in a background thread: keep the program alive
        time.sleep(1)


if __name__ == "__main__":
    main()

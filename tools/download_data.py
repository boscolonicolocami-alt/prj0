"""Download a small, reproducible subset of the objects and HDRIs.

The full object dataset is 182 GB and the workstation disk is almost full, so we
never download everything: we read the dataset's index (a table with one row per
object), pick a few objects with a seeded random generator, and fetch only those.

We want objects a robot hand can pick up, so an object is kept only if:
  * it is rigid (no moving parts) and its shape is faithful to the original;
  * its family (category) is one of GRASPABLE_FAMILIES: no buildings or aircraft;
  * its longest side is between --min-size and --max-size (default 3-30 cm).
The first two are read from the index. The size is not in the index, so each
candidate is downloaded, measured with Blender, and deleted if it does not fit.

Usage (from the repo root):
    uv run python tools/download_data.py --num-objects 20 --num-hdris 20

Everything goes to ~/data (outside the git repo):
    ~/data/objs/usda/....usda    the objects
    ~/data/objs/index.json       what was downloaded: paths, category, size, licence, ...
    ~/data/hdris/data/....exr    the environment maps

Running it again with the same arguments gives the same selection (that is what
the seed is for), and files already present are not downloaded again.
"""

import argparse
import json
from pathlib import Path

import bpy  # Blender as a Python module, used here only to measure objects
import numpy as np
import pyarrow.parquet as pq  # reads .parquet files (a compressed table format)
from huggingface_hub import HfApi, hf_hub_download
from mathutils import Vector  # Blender's own small vector type

# Constants: written in UPPER_CASE by convention, never changed at runtime.
OBJ_REPO = "Sandflow/sand3d-objaverse"
HDRI_REPO = "leodriesch/open-hdri-1k"
# The index is split into 13 "shards" of ~120 MB each (~5000 objects per shard).
# One shard is plenty to choose from for now.
OBJ_INDEX_SHARD = "data/objaverse/train-00000-of-00013.parquet"
# Columns we need from the index. The "render" column (a picture of each object)
# is the heavy one, and we skip it.
OBJ_COLUMNS = ["id", "usda_path", "family", "f_score", "n_joints",
               "license", "source_license", "attribution"]

# Families whose objects can be hand-sized. Left out: furniture, building, vehicle,
# aircraft or spacecraft, watercraft, architectural element, bathroom fixture,
# garden or outdoor, machine or industrial, home appliance, animal gear, weapon or armour.
# This list only avoids pointless downloads: the size check is the real filter
# (a "lighting" object can be a bulb or a 2 m street lamp).
# A set (like a Java HashSet): `in` checks membership in constant time.
GRASPABLE_FAMILIES = {
    "tableware", "cookware", "container", "packaging", "food and drink",
    "hand tool", "power tool", "fastener or hardware", "measuring instrument",
    "stationery", "toy or game", "sports equipment", "electronics",
    "kitchen appliance", "medical or personal care", "lighting", "musical instrument",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path.home() / "data",
                        help="where to put the data (default: ~/data)")
    parser.add_argument("--num-objects", type=int, default=20)
    parser.add_argument("--num-hdris", type=int, default=20)
    parser.add_argument("--min-f-score", type=float, default=0.85,
                        help="keep objects whose shape matches the original at least this well (0-1)")
    parser.add_argument("--min-size", type=float, default=0.03,
                        help="smallest allowed longest side, in metres (default 3 cm)")
    parser.add_argument("--max-size", type=float, default=0.30,
                        help="largest allowed longest side, in metres (default 30 cm)")
    parser.add_argument("--seed", type=int, default=0,
                        help="same seed -> same selection of objects and HDRIs")
    return parser.parse_args()


def measure_object(usda_path: Path) -> np.ndarray:
    """Size (x, y, z) in metres of the box that contains the whole object.

    Same computation as load_object() in render_object.py: import the file into
    an empty Blender scene and take the bounding box of all its mesh parts.
    """
    bpy.ops.wm.read_factory_settings(use_empty=True)  # empty scene: measure only this object
    bpy.ops.wm.usd_import(filepath=str(usda_path), import_cameras=False, import_lights=False)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        return np.zeros(3)  # nothing to grasp: size 0 fails the min-size check
    # Each part's bound_box is 8 corners in the part's own frame; matrix_world
    # moves them into the object frame (parts can be shifted and rotated).
    corners = np.array([part.matrix_world @ Vector(c) for part in meshes for c in part.bound_box])
    return corners.max(axis=0) - corners.min(axis=0)


def download_objects(out_dir: Path, num: int, min_f_score: float,
                     min_size: float, max_size: float, rng: np.random.Generator):
    # 1. Download the index shard (skipped if already there).
    shard_path = hf_hub_download(OBJ_REPO, OBJ_INDEX_SHARD, repo_type="dataset",
                                 local_dir=out_dir)

    # 2. Read it as a list of dicts: [{"id": ..., "usda_path": ..., ...}, ...]
    rows = pq.read_table(shard_path, columns=OBJ_COLUMNS).to_pylist()

    # 3. Cheap filters, using only the index (nothing to download yet): rigid
    #    (no joints, so no moving parts), good shape, a hand-sized family.
    #    This is a "list comprehension": a compact for-loop that builds a list.
    candidates = [r for r in rows
                  if r["n_joints"] == 0
                  and r["f_score"] >= min_f_score
                  and r["family"] in GRASPABLE_FAMILIES]
    print(f"index: {len(rows)} objects, {len(candidates)} candidates "
          f"(rigid, f_score >= {min_f_score}, graspable family)")

    # 4. Visit the candidates in a random order and keep the first `num` that are
    #    hand-sized. rng.permutation(n) is a shuffled list of 0..n-1: the order,
    #    and so the selection, depends only on the seed.
    chosen = []
    for i in rng.permutation(len(candidates)):
        if len(chosen) == num:
            break
        row = candidates[i]
        local = Path(hf_hub_download(OBJ_REPO, row["usda_path"], repo_type="dataset",
                                     local_dir=out_dir))
        size = measure_object(local)
        longest = size.max()
        if min_size <= longest <= max_size:  # Python allows chained comparisons
            row["local_path"] = str(local)
            row["size_m"] = size.round(4).tolist()  # numpy array -> plain list for JSON
            chosen.append(row)
            print(f"  [{len(chosen)}/{num}] keep {row['family']:<24} {longest * 100:5.1f} cm  {local.name}")
        else:
            local.unlink()  # delete it: not hand-sized, and the disk is almost full
            print(f"         skip {row['family']:<24} {longest * 100:5.1f} cm")
    if len(chosen) < num:
        print(f"WARNING: only {len(chosen)} objects passed the filters")

    # 5. Write down what we have. The licences matter: CC-BY requires attribution
    #    if we ever publish images made from these objects.
    index_path = out_dir / "index.json"
    index_path.write_text(json.dumps(chosen, indent=2))
    print(f"wrote {index_path}")


def download_hdris(out_dir: Path, num: int, rng: np.random.Generator):
    # List every file in the dataset and keep the 1k EXR images.
    # sorted() matters: the server's order is not guaranteed, and the random
    # choice must run on the same list every time to be reproducible.
    files = HfApi().list_repo_files(HDRI_REPO, repo_type="dataset")
    exrs = sorted(f for f in files if f.endswith("_1k.exr"))
    print(f"hdris: {len(exrs)} available")

    picked = rng.choice(len(exrs), size=min(num, len(exrs)), replace=False)
    for k, i in enumerate(picked, start=1):
        local = hf_hub_download(HDRI_REPO, exrs[i], repo_type="dataset", local_dir=out_dir)
        print(f"  [{k}/{len(picked)}] {Path(local).name}")


def main():
    args = parse_args()
    # Random generators created from the seed: every random choice comes from them.
    # Two separate ones, so that asking for more objects does not change which
    # HDRIs get picked (with a single shared generator it would).
    download_objects(args.data_dir / "objs", args.num_objects, args.min_f_score,
                     args.min_size, args.max_size, np.random.default_rng(args.seed))
    download_hdris(args.data_dir / "hdris", args.num_hdris,
                   np.random.default_rng(args.seed))


if __name__ == "__main__":
    main()

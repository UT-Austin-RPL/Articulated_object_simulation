#!/usr/bin/env python3
"""Rebuild both occupancy states of trusted Ditto NPZs into a new dataset."""
import argparse
from collections import Counter
from functools import lru_cache, partial
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
import zipfile

import numpy as np
import trimesh

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from s2u.utils.implicit import sample_pose_occupancy
from s2u.utils.libmesh import inside_mesh

PREDICATE = hashlib.sha256(Path(inside_mesh.__file__).read_bytes()).hexdigest()


@lru_cache(maxsize=8192)
def loads_as_scene(path):
    return isinstance(trimesh.load(path), trimesh.Scene)


def sampling_method(data, override):
    if override:
        return override
    # generate_data_s2m.sh uses mix throughout. generate_data_pnm.sh uses
    # mix for training and uniform for validation and test (test CLI default).
    parts = Path(str(data["object_path"].item())).parts
    if "Shape2Motion" in parts:
        return "mix"
    if "PartNetMobility" in parts:
        split = parts[parts.index("PartNetMobility") + 1]
        if split in ("train", "val", "test"):
            return "mix" if split == "train" else "uniform"
    raise ValueError("Unknown generation profile; supply --sample-method")


def rebuild(data, poses, args, method):
    result = {}
    for state, links in poses.items():
        points_key, labels_key = state + "_p_occ", state + "_occ_list"
        old_points, old_labels = data[points_key], data[labels_key]
        points, labels = sample_pose_occupancy(
            links, args.num_point_occ, method, args.occ_var, args.asset_root
        )
        labels = np.asarray(labels)
        # The mix sampler intentionally rounds down per link. Compare actual
        # lengths, not the requested count, to avoid rounding a second time.
        if points.shape != old_points.shape or labels.shape != old_labels.shape:
            raise ValueError(
                f"{state}: generated {points.shape}/{labels.shape}, expected "
                f"{old_points.shape}/{old_labels.shape}; check sampling options"
            )
        if not labels.any():
            raise ValueError(f"{state}: empty occupancy; check mesh and historical ray predicate")
        if state == "start":
            joint = int(data["joint_index"].item())
            matches = [i for i, key in enumerate(links) if int(key.rsplit("_", 1)[1]) == joint]
            if len(matches) != 1 or not labels[matches[0]].any():
                raise ValueError(f"Missing or empty target occupancy for joint {joint}")
        if not np.isfinite(points).all():
            raise ValueError(f"{state}: non-finite queries")
        result[points_key] = points.astype(old_points.dtype, copy=False)
        result[labels_key] = labels.astype(old_labels.dtype, copy=False)
    return result


def write_archive(source, dest, replacements, signature):
    # Copy untouched .npy members byte-for-byte, including pickled metadata.
    # Publish atomically without replacing a competing worker's output.
    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".partial") as tmp:
        with zipfile.ZipFile(source) as src, zipfile.ZipFile(
            tmp, "w", compression=zipfile.ZIP_DEFLATED
        ) as dst:
            for name in src.namelist():
                key = name[:-4]
                if name.endswith(".npy") and key in replacements:
                    with dst.open(name, "w") as stream:
                        np.lib.format.write_array(stream, replacements[key], allow_pickle=False)
                else:
                    dst.writestr(name, src.read(name))
            dst.comment = signature
        tmp.flush()
        os.link(tmp.name, dest)


def process(path, args):
    try:
        with np.load(path, allow_pickle=True) as data:
            poses = {s: data[s + "_mesh_pose_dict"].item() for s in ("start", "end")}
            if args.check_only or args.only_affected:
                affected = any(
                    loads_as_scene(args.asset_root / filename)
                    for links in poses.values() for entries in links.values()
                    for filename, _, _ in entries if not filename.startswith("#")
                )
                if args.check_only:
                    return ("scene" if affected else "ordinary"), path, ""
                if not affected:
                    if args.link_unaffected:
                        dest = args.output / "scenes" / path.name
                        if args.resume and dest.is_symlink() and dest.samefile(path):
                            return "resumed", path, ""
                        dest.symlink_to(path.resolve())
                        return "linked", path, ""
                    return "skipped", path, ""

            if any(key.endswith("_occ_density") for key in data.files):
                raise ValueError("Point-dependent occupancy densities require recomputation")
            dest = args.output / "scenes" / path.name
            method = sampling_method(data, args.sample_method)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            signature = (
                f"scene-v1 {digest} {method} {args.num_point_occ} {args.occ_var} "
                f"{args.asset_root} {PREDICATE}"
            ).encode()
            if dest.exists() or dest.is_symlink():
                if args.resume and not dest.is_symlink():
                    with zipfile.ZipFile(dest) as archive:
                        if archive.comment == signature and archive.testzip() is None:
                            return "resumed", path, ""
                raise FileExistsError(f"Output exists or resume mismatch: {dest}")
            np.random.seed(int(digest[:8], 16))
            replacements = rebuild(data, poses, args, method)
            write_archive(path, dest, replacements, signature)
            return "repaired", path, method
    except Exception as exc:
        return "failed", path, f"{type(exc).__name__}: {exc}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="One .npz, a split root or its scenes directory")
    parser.add_argument("-o", "--output", type=Path, help="New split root; writes scenes/*.npz")
    parser.add_argument("--asset-root", type=Path, default=PROJECT, help="Root containing data/urdfs")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--check-only", action="store_true", help="List Scene exposure without writing")
    parser.add_argument("--only-affected", action="store_true", help="Repair only files with Scene assets")
    parser.add_argument("--link-unaffected", action="store_true", help="Symlink ordinary inputs into the new split")
    parser.add_argument("--resume", action="store_true", help="Skip matching complete outputs")
    parser.add_argument("--sample-method", choices=["mix", "uniform", "surface"],
                        help="Override the repository Shape2Motion/PartNetMobility profiles")
    parser.add_argument("--num-point-occ", type=int, default=100000, help="Original CLI count before rounding")
    parser.add_argument("--occ-var", type=float, default=0.005, help="Original generator noise parameter")
    args = parser.parse_args()
    if args.workers < 1 or args.num_point_occ < 1 or not np.isfinite(args.occ_var) or args.occ_var < 0:
        parser.error("Invalid worker count, point count or variance")
    if args.link_unaffected and not args.only_affected:
        parser.error("--link-unaffected requires --only-affected")
    args.asset_root = args.asset_root.resolve()
    source = args.source
    if source.is_file() and source.suffix == ".npz":
        files = [source]
    else:
        folder = source / "scenes" if (source / "scenes").is_dir() else source
        files = sorted(folder.glob("*.npz"))
    if not files:
        parser.error("No input NPZ files found")
    if not args.check_only:
        if not args.output:
            parser.error("Supply --output for repairs")
        folder = args.output / "scenes"
        if folder.resolve() == files[0].parent.resolve():
            parser.error("Input and output directories must differ")
        folder.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    worker = partial(process, args=args)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, (status, path, reason) in enumerate(pool.imap_unordered(worker, files), 1):
            counts[status] += 1
            print(f"[{i}/{len(files)}] {status} {path} {reason}", flush=True)
    print(f"total={len(files)} failed={counts['failed']} counts={dict(counts)}")
    return int(counts["failed"] > 0)


if __name__ == "__main__":
    sys.exit(main())

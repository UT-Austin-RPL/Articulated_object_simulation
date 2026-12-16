"""Independent spatial checks for the two NPZ validators (trusted input)."""
from functools import lru_cache
import os

import numpy as np
from scipy.spatial import cKDTree
import trimesh


METRICS = ("occ_outside", "mobile_outside", "max_link_mismatch",
           "mobile_coverage", "mobile_pc_coverage", "empty_links")


def spatial_columns():
    return {state + "_" + name: "" for state in ("start", "end") for name in METRICS}


@lru_cache(maxsize=24)
def local_parts(path):
    """Read node matrices explicitly, independently of the generator's dump()."""
    obj = trimesh.load(path)
    if isinstance(obj, trimesh.Trimesh):
        return [(obj.vertices, obj.faces)]
    parts = []
    for node in obj.graph.nodes_geometry:
        matrix, name = obj.graph[node]
        mesh = obj.geometry[name]
        vertices = mesh.vertices @ matrix[:3, :3].T + matrix[:3, 3]
        parts.append((vertices, mesh.faces))
    return parts


def reference_parts(entries, root):
    for filename, scale, pose in entries:
        filename = os.fsdecode(filename)
        if filename.startswith("#"):
            box = trimesh.creation.box(extents=scale)
            parts = [(box.vertices, box.faces)]
            scale = 1
        else:
            parts = local_parts(root / filename)
        pose = np.asarray(pose)
        for vertices, faces in parts:
            yield (vertices * scale) @ pose[:3, :3].T + pose[:3, 3], faces


def check_spatial(arrays, poses, targets, row, args, errors, warnings):
    pc = np.vstack((arrays["pc_start"], arrays["pc_end"]))
    center = (pc.min(0) + pc.max(0)) / 2
    scale = np.ptp(pc, axis=0).max() * (1 + args.norm_padding)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid normalization scale")
    for state, links in poses.items():
        prefix = state + "_"
        points = arrays[prefix + "p_occ"].astype(float)
        labels = arrays[prefix + "occ_list"].astype(bool)
        target = targets[state]
        outside = (np.abs(points - center) > 0.55 * scale).any(axis=1)
        for name, mask in (("occ", labels.any(0)), ("mobile", labels[target])):
            if mask.any():
                fraction = outside[mask].mean()
                row[prefix + name + "_outside"] = fraction
                if fraction > 0.1:
                    warnings.append(f"{state} {name}: {fraction:.1%} outside inference cube")

        empty = []
        mismatch = []
        for index, (key, entries) in enumerate(links.items()):
            positive = points[labels[index]]
            if not len(positive):
                empty.append(key)
                continue

            # A true interior point must be inside a visual's bounding box.
            # Use one box per visual, not per disconnected material group.
            inside = np.zeros(len(positive), dtype=bool)
            surfaces = []
            for entry in entries:
                parts = list(reference_parts([entry], args.asset_root))
                vertices = np.vstack([v for v, _ in parts])
                lower = vertices.min(0) - 0.002 * scale
                upper = vertices.max(0) + 0.002 * scale
                inside |= ((positive >= lower) & (positive <= upper)).all(axis=1)
                if index == target:
                    surfaces.extend(trimesh.Trimesh(vertices=v, faces=f, process=False)
                                    for v, f in parts)
            missed = 1.0 - inside.mean()
            mismatch.append(missed)
            if missed > 0.02:
                messages = errors if missed > 0.5 and len(positive) >= 32 else warnings
                messages.append(f"{state} {key}: {missed:.1%} positives beyond visual bounds")
            if index == target:
                surface, _ = trimesh.sample.sample_surface(
                    trimesh.util.concatenate(surfaces), 4000, seed=42)
                observed = arrays["pc_" + state][arrays["pc_seg_" + state].astype(bool)]
                tree = cKDTree(positive)
                for name, query in (("mobile", surface), ("mobile_pc", observed)):
                    if len(query):
                        coverage = (tree.query(query)[0] <= 0.02 * scale).mean()
                        row[prefix + name + "_coverage"] = coverage
                        if coverage < 0.3:
                            warnings.append(f"{state} {name} coverage {coverage:.1%}; "
                                            "check sampling density, alignment and mesh topology")
        row[prefix + "max_link_mismatch"] = max(mismatch, default=0.0)
        row[prefix + "empty_links"] = ",".join(empty)
        if empty:
            warnings.append(f"{state} links with no positives: {','.join(empty)}")

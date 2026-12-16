#!/usr/bin/env python3
# Validate PartNetMobility NPZ files for compatibility with Ditto GeoArtDatasetV0.
# Run in the ditto-data environment.
# Only inspect trusted, self-generated NPZ files: mesh dictionaries use pickle.

import argparse
import csv
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

if __package__:
    from .occupancy_checks import check_spatial, spatial_columns
else:
    from occupancy_checks import check_spatial, spatial_columns

ARRAY_KEYS = {
    "pc_start", "pc_start_end", "pc_seg_start",
    "pc_end", "pc_end_start", "pc_seg_end",
    "state_start", "state_end", "screw_axis", "screw_moment",
    "joint_type", "joint_index",
    "start_p_occ", "start_occ_list", "end_p_occ", "end_occ_list",
    "object_path",
}
MESH_KEYS = {"start_mesh_pose_dict", "end_mesh_pose_dict"}
ALL_KEYS = ARRAY_KEYS | MESH_KEYS
POINT_KEYS = ("pc_start", "pc_start_end", "pc_end", "pc_end_start",
              "start_p_occ", "end_p_occ")


def add_error(errors, message):
    errors.append(message)


def add_warning(warnings, message):
    warnings.append(message)


def get_scalar(value, name, errors):
    arr = np.asarray(value)
    if arr.size != 1:
        add_error(errors, "{} must be scalar; got shape {}".format(name, arr.shape))
        return None
    return arr.reshape(-1)[0]


def get_int(value, name, errors):
    value = get_scalar(value, name, errors)
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        add_error(errors, "{} is not numeric: {!r}".format(name, value))
        return None
    if not np.isfinite(number) or not number.is_integer():
        add_error(errors, "{} must be a finite integer; got {!r}".format(name, value))
        return None
    return int(number)


def get_float(value, name, errors):
    value = get_scalar(value, name, errors)
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        add_error(errors, "{} is not numeric: {!r}".format(name, value))
        return None
    if not np.isfinite(number):
        add_error(errors, "{} is not finite".format(name))
        return None
    return number


def check_xyz_array(name, arr, errors):
    if arr.ndim != 2 or arr.shape[1] != 3:
        add_error(errors, "{} must have shape (N, 3); got {}".format(name, arr.shape))
        return False
    if arr.shape[0] == 0:
        add_error(errors, "{} is empty".format(name))
        return False
    if not np.issubdtype(arr.dtype, np.number):
        add_error(errors, "{} must be numeric; got {}".format(name, arr.dtype))
        return False
    if not np.all(np.isfinite(arr)):
        add_error(errors, "{} contains NaN/Inf".format(name))
        return False
    return True


def check_binary_vector(name, arr, expected_len, errors):
    if arr.ndim != 1 or arr.shape[0] != expected_len:
        add_error(errors, "{} must have shape ({},); got {}".format(
            name, expected_len, arr.shape))
        return None
    if not np.issubdtype(arr.dtype, np.number) and arr.dtype != np.bool_:
        add_error(errors, "{} must be boolean/binary; got {}".format(name, arr.dtype))
        return None
    if not np.all(np.isfinite(arr)) or not np.all((arr == 0) | (arr == 1)):
        add_error(errors, "{} contains values other than 0/1 or non-finite values".format(name))
        return None
    return arr.astype(bool)


def check_occ_matrix(name, arr, point_count, errors):
    if arr.ndim != 2:
        add_error(errors, "{} must have shape (num_links, num_points); got {}".format(
            name, arr.shape))
        return False
    if arr.shape[0] < 2:
        add_error(errors, "{} has fewer than 2 link occupancy rows: {}".format(name, arr.shape))
        return False
    if arr.shape[1] != point_count:
        add_error(errors, "{} point dimension {} does not match point cloud count {}".format(
            name, arr.shape[1], point_count))
        return False
    # Ditto's occ_to_binary_label uses occupancy rows as boolean masks.
    if arr.dtype != np.bool_:
        add_error(errors, "{} must have bool dtype for Ditto boolean indexing; got {}".format(
            name, arr.dtype))
        return False
    return True


def occ_to_binary_label_like_ditto(occ_matrix, index):
    # Mirrors src/utils/misc.py:occ_to_binary_label.
    occ_list = [row for row in occ_matrix]
    occ_fore = occ_list.pop(index)
    occ_back = np.zeros_like(occ_fore)
    for other in occ_list:
        occ_back += other
    occ_label = np.zeros_like(occ_fore, dtype=np.int64)
    seg_label = np.zeros_like(occ_fore, dtype=np.int64)
    occ_label[occ_back] = 1
    occ_label[occ_fore] = 1
    seg_label[occ_fore] = 1
    return occ_label, seg_label, occ_fore, occ_back


def sample_point_cloud_like_ditto(pc, count, rng):
    n = pc.shape[0]
    if n == 0:
        raise ValueError("cannot sample from an empty point set")
    indices = rng.choice(np.arange(n), size=(count,), replace=(count > n))
    return pc[indices], indices


def rotation_matrix(axis, theta):
    x, y, z = axis
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return (np.eye(3) * np.cos(theta)
            + skew * np.sin(theta)
            + (1.0 - np.cos(theta)) * np.outer(axis, axis))


def transform_for_joint(axis, moment, joint_type, delta):
    transform = np.eye(4)
    if joint_type == 0:
        center = np.cross(axis, moment)
        rot = rotation_matrix(axis, delta)
        transform[:3, :3] = rot
        transform[:3, 3] = center - rot.dot(center)
    else:
        transform[:3, 3] = axis * delta
    return transform


def max_abs_error(a, b):
    if a.size == 0:
        return 0.0
    return float(np.max(np.abs(a - b)))


def unpack_mesh_dict(path, key):
    with np.load(str(path), allow_pickle=True) as data:
        raw = np.asarray(data[key])
        if raw.size != 1:
            raise ValueError("{} must be a scalar object array".format(key))
        result = raw.item()
    if not isinstance(result, dict):
        raise ValueError("{} does not contain a dict".format(key))
    return result


def link_suffix(key):
    try:
        parts = str(key).rsplit("_", 1)
        return int(parts[1]) if len(parts) == 2 else None
    except (TypeError, ValueError):
        return None


def validate_mesh_dict(mesh_dict, name, errors):
    for link_key, entries in mesh_dict.items():
        if not isinstance(link_key, str):
            add_error(errors, "{} contains a non-string link key".format(name))
            continue
        if not isinstance(entries, (list, tuple)) or len(entries) == 0:
            add_error(errors, "{}[{}] has no mesh entries".format(name, link_key))
            continue
        for entry_index, entry in enumerate(entries):
            label = "{}[{}][{}]".format(name, link_key, entry_index)
            if not isinstance(entry, (list, tuple)) or len(entry) != 3:
                add_error(errors, "{} must be (mesh_path, scale, pose)".format(label))
                continue
            mesh_path, scale, pose = entry
            if not isinstance(mesh_path, (str, bytes)):
                add_error(errors, "{} mesh_path must be a string".format(label))
            scale_arr = np.asarray(scale)
            pose_arr = np.asarray(pose)
            if scale_arr.size == 0 or not np.issubdtype(scale_arr.dtype, np.number):
                add_error(errors, "{} scale is empty/non-numeric".format(label))
            elif not np.all(np.isfinite(scale_arr)):
                add_error(errors, "{} scale contains NaN/Inf".format(label))
            if pose_arr.shape != (4, 4):
                add_error(errors, "{} pose must have shape (4, 4); got {}".format(
                    label, pose_arr.shape))
            elif not np.issubdtype(pose_arr.dtype, np.number) or not np.all(np.isfinite(pose_arr)):
                add_error(errors, "{} pose is non-numeric or contains NaN/Inf".format(label))


def empty_row(path):
    return {
        "file": path.name,
        "status": "FAIL",
        "object_path": "",
        "joint_type": "",
        "joint_index": "",
        "occ_index": "",
        "end_occ_index": "",
        "pc_start_n": "",
        "pc_end_n": "",
        "start_occ_n": "",
        "start_links": "",
        "target_occ_n": "",
        "union_occ_n": "",
        "background_occ_n": "",
        "end_target_occ_n": "",
        "end_union_occ_n": "",
        "end_background_occ_n": "",
        "pc_seg_start_mobile_n": "",
        "pc_seg_end_mobile_n": "",
        "start_transform_max_error": "",
        "end_transform_max_error": "",
        "errors": "",
        "warnings": "",
        **spatial_columns(),
    }

def validate_one(path, args, file_index):
    errors = []
    warnings = []
    row = empty_row(path)

    try:
        with zipfile.ZipFile(str(path), "r") as archive:
            bad_member = archive.testzip()
            if bad_member is not None:
                add_error(errors, "ZIP CRC failure in {}".format(bad_member))
                raise ValueError("archive CRC failure")
    except Exception as exc:
        add_error(errors, "NPZ/ZIP archive is unreadable: {}".format(exc))
        row["errors"] = " | ".join(errors)
        return row

    arrays = {}
    try:
        # This mirrors the training loader's default np.load(..., allow_pickle=False).
        with np.load(str(path), allow_pickle=False) as data:
            keys = set(data.files)
            missing = sorted(ALL_KEYS - keys)
            if missing:
                add_error(errors, "missing fields: {}".format(", ".join(missing)))
            for key in ARRAY_KEYS:
                if key in keys:
                    arrays[key] = np.asarray(data[key])
    except Exception as exc:
        add_error(errors, "failed to read training arrays with allow_pickle=False: {}".format(exc))
        row["errors"] = " | ".join(errors)
        return row

    # Point clouds and occupancy query points.
    valid_points = {}
    for key in POINT_KEYS:
        if key in arrays:
            valid_points[key] = check_xyz_array(key, arrays[key], errors)

    if valid_points.get("pc_start"):
        row["pc_start_n"] = int(arrays["pc_start"].shape[0])
        if arrays["pc_start"].shape[0] < args.min_point_cloud:
            add_error(errors, "pc_start has only {} points (< min {})".format(
                arrays["pc_start"].shape[0], args.min_point_cloud))
        elif arrays["pc_start"].shape[0] < args.warn_point_cloud:
            add_warning(warnings, "pc_start has fewer than {} points; low observed point count (Ditto supports sampling with replacement)".format(
                args.warn_point_cloud))
    if valid_points.get("pc_end"):
        row["pc_end_n"] = int(arrays["pc_end"].shape[0])
        if arrays["pc_end"].shape[0] < args.min_point_cloud:
            add_error(errors, "pc_end has only {} points (< min {})".format(
                arrays["pc_end"].shape[0], args.min_point_cloud))
        elif arrays["pc_end"].shape[0] < args.warn_point_cloud:
            add_warning(warnings, "pc_end has fewer than {} points; low observed point count (Ditto supports sampling with replacement)".format(
                args.warn_point_cloud))

    if valid_points.get("pc_start") and valid_points.get("pc_start_end"):
        if arrays["pc_start"].shape != arrays["pc_start_end"].shape:
            add_error(errors, "pc_start_end shape differs from pc_start")
    if valid_points.get("pc_end") and valid_points.get("pc_end_start"):
        if arrays["pc_end"].shape != arrays["pc_end_start"].shape:
            add_error(errors, "pc_end_start shape differs from pc_end")

    seg_start = None
    seg_end = None
    if valid_points.get("pc_start") and "pc_seg_start" in arrays:
        seg_start = check_binary_vector("pc_seg_start", arrays["pc_seg_start"],
                                         arrays["pc_start"].shape[0], errors)
        if seg_start is not None:
            n_mobile = int(np.count_nonzero(seg_start))
            row["pc_seg_start_mobile_n"] = n_mobile
            if n_mobile == 0:
                add_error(errors, "pc_seg_start has no mobile points")
            elif n_mobile < 32:
                add_warning(warnings, "pc_seg_start has fewer than 32 mobile points")
            if n_mobile == seg_start.size:
                add_warning(warnings, "pc_seg_start labels every point as mobile")
    if valid_points.get("pc_end") and "pc_seg_end" in arrays:
        seg_end = check_binary_vector("pc_seg_end", arrays["pc_seg_end"],
                                       arrays["pc_end"].shape[0], errors)
        if seg_end is not None:
            n_mobile = int(np.count_nonzero(seg_end))
            row["pc_seg_end_mobile_n"] = n_mobile
            if n_mobile == 0:
                add_error(errors, "pc_seg_end has no mobile points")
            elif n_mobile < 32:
                add_warning(warnings, "pc_seg_end has fewer than 32 mobile points")
            if n_mobile == seg_end.size:
                add_warning(warnings, "pc_seg_end labels every point as mobile")

    # Scalars and joint screw.
    joint_type = get_int(arrays["joint_type"], "joint_type", errors) if "joint_type" in arrays else None
    joint_index = get_int(arrays["joint_index"], "joint_index", errors) if "joint_index" in arrays else None
    state_start = get_float(arrays["state_start"], "state_start", errors) if "state_start" in arrays else None
    state_end = get_float(arrays["state_end"], "state_end", errors) if "state_end" in arrays else None
    row["joint_type"] = joint_type if joint_type is not None else ""
    row["joint_index"] = joint_index if joint_index is not None else ""
    if joint_type is not None and joint_type not in (0, 1):
        add_error(errors, "joint_type must be 0 (revolute) or 1 (prismatic)")
    if joint_index is not None and joint_index < 0:
        add_error(errors, "joint_index must be non-negative")
    if state_start is not None and state_end is not None:
        if abs(state_end - state_start) <= 1e-8:
            add_error(errors, "state_start and state_end are identical")

    axis = None
    moment = None
    if "screw_axis" in arrays:
        axis = np.asarray(arrays["screw_axis"], dtype=np.float64)
        if axis.shape != (3,) or not np.all(np.isfinite(axis)):
            add_error(errors, "screw_axis must be a finite vector with shape (3,)")
            axis = None
        else:
            axis_norm = float(np.linalg.norm(axis))
            if not (0.99 <= axis_norm <= 1.01):
                add_error(errors, "screw_axis norm is {:.6g}, expected approximately 1".format(axis_norm))
    if "screw_moment" in arrays:
        moment = np.asarray(arrays["screw_moment"], dtype=np.float64)
        if moment.shape != (3,) or not np.all(np.isfinite(moment)):
            add_error(errors, "screw_moment must be a finite vector with shape (3,)")
            moment = None
    if axis is not None and moment is not None:
        orth_error = abs(float(np.dot(axis, moment)))
        if orth_error > 1e-4 * max(1.0, float(np.linalg.norm(moment))):
            add_error(errors, "screw_moment is not perpendicular to screw_axis (dot={:.6g})".format(orth_error))

    # Validate occupancy arrays before resolving the PNM link-to-row mapping.
    start_occ = arrays.get("start_occ_list")
    end_occ = arrays.get("end_occ_list")
    start_occ_ok = False
    end_occ_ok = False
    if valid_points.get("start_p_occ") and start_occ is not None:
        start_occ_ok = check_occ_matrix("start_occ_list", start_occ,
                                         arrays["start_p_occ"].shape[0], errors)
        row["start_occ_n"] = int(arrays["start_p_occ"].shape[0])
        row["start_links"] = int(start_occ.shape[0]) if start_occ.ndim == 2 else ""
    if valid_points.get("end_p_occ") and end_occ is not None:
        end_occ_ok = check_occ_matrix("end_occ_list", end_occ,
                                       arrays["end_p_occ"].shape[0], errors)

    # PNM's joint_index is a PyBullet link index, not an occupancy row index.
    # The generator writes occupancy rows in mesh dictionary insertion order.
    # Mirror get_pnm_occ_index in the user's modified Ditto loader.
    target_rows = {}
    mesh_dicts = {}
    for state, occ, occ_ok in (("start", start_occ, start_occ_ok),
                               ("end", end_occ, end_occ_ok)):
        name = state + "_mesh_pose_dict"
        try:
            mesh_dict = unpack_mesh_dict(path, name)
            mesh_dicts[state] = mesh_dict
            validate_mesh_dict(mesh_dict, name, errors)
            keys = list(mesh_dict.keys())
            if not occ_ok:
                continue
            if len(keys) != occ.shape[0]:
                add_error(errors, "{} occupancy_mesh_count_mismatch: {} keys, {} rows".format(
                    state, len(keys), occ.shape[0]))
                continue
            if joint_index is None or joint_index < 0:
                continue
            matches = [i for i, key in enumerate(keys) if link_suffix(key) == joint_index]
            if not matches:
                add_error(errors, "{} target_link_missing: PyBullet link {}".format(state, joint_index))
                continue
            if len(matches) != 1:
                add_error(errors, "{} target_link_ambiguous: PyBullet link {} at rows {}".format(
                    state, joint_index, matches))
                continue
            target_row = matches[0]
            target_rows[state] = target_row
            row["occ_index" if state == "start" else "end_occ_index"] = target_row
            if not mesh_dict[keys[target_row]]:
                add_error(errors, "{} target link {} has no mesh geometry".format(state, keys[target_row]))
        except Exception as exc:
            add_error(errors, "{} missing/unreadable: {}".format(name, exc))

    # Compare metadata for the same asset across states.  Different insertion
    # order alone is not an index error, as each state is mapped independently.
    if "start" in mesh_dicts and "end" in mesh_dicts:
        start_mesh, end_mesh = mesh_dicts["start"], mesh_dicts["end"]
        if set(start_mesh) != set(end_mesh):
            add_error(errors, "start/end mesh pose dictionaries have different link keys")
        elif list(start_mesh) != list(end_mesh):
            add_warning(warnings, "start/end mesh link order differs; mapped each state separately")
        try:
            for key in set(start_mesh) & set(end_mesh):
                a_entries, b_entries = start_mesh[key], end_mesh[key]
                if len(a_entries) != len(b_entries):
                    add_error(errors, "mesh entry count changed for link {}".format(key))
                    continue
                for i, (a_entry, b_entry) in enumerate(zip(a_entries, b_entries)):
                    if a_entry[0] != b_entry[0]:
                        add_error(errors, "mesh path changed for link {} entry {}".format(key, i))
                    if not np.allclose(np.asarray(a_entry[1]), np.asarray(b_entry[1]), rtol=1e-5, atol=1e-7):
                        add_error(errors, "mesh scale changed for link {} entry {}".format(key, i))
        except Exception as exc:
            add_error(errors, "cannot compare start/end mesh metadata: {}".format(exc))

    for state, occ in (("start", start_occ), ("end", end_occ)):
        if state not in target_rows:
            continue
        occ_label, _, occ_fore, occ_back = occ_to_binary_label_like_ditto(
            occ, target_rows[state])
        target_count = int(np.count_nonzero(occ_fore))
        union_count = int(np.count_nonzero(occ_label))
        back_count = int(np.count_nonzero(occ_back))
        prefix = "" if state == "start" else "end_"
        row[prefix + "target_occ_n"] = target_count
        row[prefix + "union_occ_n"] = union_count
        row[prefix + "background_occ_n"] = back_count
        if state == "start":
            if target_count == 0:
                add_error(errors, "target moving link occupancy is empty; no positive mobile segmentation supervision")
            elif target_count < args.min_target_occ:
                add_warning(warnings, "target moving link has only {} positive occupancy points".format(target_count))
            if union_count == 0:
                add_error(errors, "union occupancy is empty; Ditto V0 cannot sample p_seg")
            elif union_count == occ_label.size:
                add_warning(warnings, "occupancy labels contain no outside/negative samples")
            if back_count == 0:
                add_warning(warnings, "no occupied samples found in links other than the target link")
        else:
            # V0/V1 use start occupancy; end occupancy is still checked for data quality.
            if target_count == 0:
                add_warning(warnings, "end-state target moving link occupancy is empty")
            elif target_count < args.min_target_occ:
                add_warning(warnings, "end-state target moving link has only {} positive occupancy points".format(target_count))
            if union_count == 0:
                add_warning(warnings, "end-state union occupancy is empty")
            elif union_count == occ_label.size:
                add_warning(warnings, "end-state occupancy labels contain no outside/negative samples")
            if back_count == 0:
                add_warning(warnings, "end-state has no occupied samples in links other than the target link")

    # Provenance path.
    if "object_path" in arrays:
        raw_path = get_scalar(arrays["object_path"], "object_path", errors)
        if raw_path is not None:
            if isinstance(raw_path, bytes):
                raw_path = raw_path.decode("utf-8", errors="replace")
            object_path = str(raw_path)
            row["object_path"] = object_path
            if not object_path.lower().endswith(".urdf"):
                add_error(errors, "object_path does not point to a .urdf file")
            elif not (args.asset_root / object_path).exists():
                add_warning(warnings, "object_path does not exist under asset root")
            if args.expected_source and ("/" + args.expected_source.strip("/").replace("\\", "/") + "/") not in ("/" + object_path.replace("\\", "/").strip("/") + "/"):
                add_error(errors, "object_path is outside expected source split {!r}".format(
                    args.expected_source))

    # Internal canonicalization invariants and GT screw transform.
    if (seg_start is not None and axis is not None and moment is not None
            and joint_type in (0, 1) and state_start is not None and state_end is not None
            and valid_points.get("pc_start") and valid_points.get("pc_start_end")
            and arrays["pc_start"].shape == arrays["pc_start_end"].shape):
        pc0 = arrays["pc_start"].astype(np.float64, copy=False)
        pc0_to_end = arrays["pc_start_end"].astype(np.float64, copy=False)
        static_err = max_abs_error(pc0_to_end[~seg_start], pc0[~seg_start])
        if static_err > args.transform_tolerance:
            add_error(errors, "pc_start_end changed static points (max error {:.6g})".format(static_err))
        transform = transform_for_joint(axis, moment, joint_type, state_end - state_start)
        expected = pc0.copy()
        expected[seg_start] = pc0[seg_start].dot(transform[:3, :3].T) + transform[:3, 3]
        err = max_abs_error(expected, pc0_to_end)
        row["start_transform_max_error"] = "{:.8g}".format(err)
        if err > args.transform_tolerance:
            add_error(errors, "pc_start_end disagrees with stored screw transform (max error {:.6g})".format(err))

    if (seg_end is not None and axis is not None and moment is not None
            and joint_type in (0, 1) and state_start is not None and state_end is not None
            and valid_points.get("pc_end") and valid_points.get("pc_end_start")
            and arrays["pc_end"].shape == arrays["pc_end_start"].shape):
        pc1 = arrays["pc_end"].astype(np.float64, copy=False)
        pc1_to_start = arrays["pc_end_start"].astype(np.float64, copy=False)
        static_err = max_abs_error(pc1_to_start[~seg_end], pc1[~seg_end])
        if static_err > args.transform_tolerance:
            add_error(errors, "pc_end_start changed static points (max error {:.6g})".format(static_err))
        transform = transform_for_joint(axis, moment, joint_type, state_start - state_end)
        expected = pc1.copy()
        expected[seg_end] = pc1[seg_end].dot(transform[:3, :3].T) + transform[:3, 3]
        err = max_abs_error(expected, pc1_to_start)
        row["end_transform_max_error"] = "{:.8g}".format(err)
        if err > args.transform_tolerance:
            add_error(errors, "pc_end_start disagrees with stored screw transform (max error {:.6g})".format(err))

    # Dry-run the relevant GeoArtDatasetV0 sampling/preprocessing path.
    try:
        required_for_dry_run = [
            "pc_start", "pc_start_end", "pc_seg_start", "pc_end", "pc_end_start",
            "pc_seg_end", "state_start", "state_end", "screw_axis", "screw_moment",
            "joint_type", "joint_index", "start_p_occ", "start_occ_list",
        ]
        if all(key in arrays for key in required_for_dry_run):
            if "start" not in target_rows:
                raise ValueError("no valid PNM occupancy row for joint_index")
            rng = np.random.RandomState(1000 + file_index)
            pc_start_sample, pc_start_idx = sample_point_cloud_like_ditto(
                arrays["pc_start"], args.num_point, rng)
            pc_end_sample, pc_end_idx = sample_point_cloud_like_ditto(
                arrays["pc_end"], args.num_point, rng)
            pc_start_end_sample = arrays["pc_start_end"][pc_start_idx]
            pc_end_start_sample = arrays["pc_end_start"][pc_end_idx]
            pc_seg_start_sample = arrays["pc_seg_start"][pc_start_idx]
            pc_seg_end_sample = arrays["pc_seg_end"][pc_end_idx]

            occ_label, seg_label, _, _ = occ_to_binary_label_like_ditto(
                arrays["start_occ_list"], target_rows["start"])
            occ_label = occ_label.astype(bool)
            positive_occ_points = arrays["start_p_occ"][occ_label]
            seg_label = seg_label[occ_label]
            p_seg_sample, seg_idx = sample_point_cloud_like_ditto(
                positive_occ_points, args.num_point_seg, rng)
            seg_label = seg_label[seg_idx]
            p_occ_sample, occ_idx = sample_point_cloud_like_ditto(
                arrays["start_p_occ"], args.num_point_occ, rng)
            occ_label_sample = occ_label[occ_idx]

            bound_max = np.maximum(pc_start_sample.max(0), pc_end_sample.max(0))
            bound_min = np.minimum(pc_start_sample.min(0), pc_end_sample.min(0))
            center = (bound_min + bound_max) / 2.0
            scale = (bound_max - bound_min).max() * (1.0 + args.norm_padding)
            if not np.isfinite(scale) or scale <= 1e-12:
                raise ValueError("normalization scale is zero/non-finite")

            pc_start_sample = (pc_start_sample - center) / scale
            pc_end_sample = (pc_end_sample - center) / scale
            pc_start_end_sample = (pc_start_end_sample - center) / scale
            pc_end_start_sample = (pc_end_start_sample - center) / scale
            p_occ_sample = (p_occ_sample - center) / scale
            p_seg_sample = (p_seg_sample - center) / scale

            screw_axis = np.asarray(arrays["screw_axis"], dtype=np.float64).copy()
            screw_moment = np.asarray(arrays["screw_moment"], dtype=np.float64).copy()
            screw_point = np.cross(screw_axis, screw_moment)
            screw_point = (screw_point - center) / scale
            if joint_type == 1:
                state_start_scaled = state_start / scale
                state_end_scaled = state_end / scale
            else:
                state_start_scaled = state_start
                state_end_scaled = state_end
            screw_moment = np.cross(screw_point, screw_axis)
            if screw_axis[2] <= -0.9 and joint_type == 0:
                screw_axis = -screw_axis
                screw_moment = -screw_moment
                state_start_scaled, state_end_scaled = state_end_scaled, state_start_scaled
            screw_point = np.cross(screw_axis, screw_moment)
            offset = p_seg_sample - screw_point
            p2l_vec = offset.dot(screw_axis)[:, None] * screw_axis[None, :] - offset
            p2l_dist = np.sqrt(np.sum(p2l_vec ** 2, axis=-1))
            p2l_vec = p2l_vec / (p2l_dist[:, None] + 1e-5)

            for name, value in (("p2l_vec", p2l_vec), ("p2l_dist", p2l_dist),
                                ("p_occ_sample", p_occ_sample), ("p_seg_sample", p_seg_sample),
                                ("occ_label_sample", occ_label_sample), ("seg_label", seg_label),
                                ("pc_start_sample", pc_start_sample), ("pc_end_sample", pc_end_sample)):
                if not np.all(np.isfinite(value)):
                    raise ValueError("{} contains NaN/Inf after V0 preprocessing".format(name))
        else:
            add_error(errors, "cannot dry-run GeoArtDatasetV0: required fields missing")
    except Exception as exc:
        add_error(errors, "GeoArtDatasetV0 dry-run failed: {}".format(exc))

    if not errors:
        try:
            check_spatial(arrays, mesh_dicts, target_rows, row, args, errors, warnings)
        except Exception as exc:
            add_error(errors, "Spatial check failed: {}".format(exc))

    row["errors"] = " | ".join(errors)
    row["warnings"] = " | ".join(warnings)
    row["status"] = "FAIL" if errors else ("WARN" if warnings else "PASS")
    return row


def main():
    parser = argparse.ArgumentParser(
        description="Check PartNetMobility NPZ files for Ditto GeoArtDatasetV0 training readiness.")
    parser.add_argument("dataset_root", type=Path,
                        help="Dataset directory containing scenes/*.npz")
    parser.add_argument("--expected-count", type=int, default=0,
                        help="Expected number of NPZ files; use 0 to disable count check (default: 0)")
    parser.add_argument("--expected-source", type=str, default=None,
                        help="Optional required substring in each object_path, e.g. PartNetMobility/train")
    parser.add_argument("--num-point", type=int, default=8192,
                        help="Ditto V0 training num_point (default: 8192)")
    parser.add_argument("--num-point-occ", type=int, default=2048,
                        help="Ditto V0 training num_point_occ (default: 2048)")
    parser.add_argument("--num-point-seg", type=int, default=512,
                        help="Ditto V0 training num_point_seg (default: 512)")
    parser.add_argument("--norm-padding", type=float, default=0.1,
                        help="Ditto V0 normalization padding (default: 0.1)")
    parser.add_argument("--min-point-cloud", type=int, default=128,
                        help="Fail if either observed point cloud has fewer points (default: 128)")
    parser.add_argument("--warn-point-cloud", type=int, default=4096,
                        help="Warn if either observed point cloud has fewer points (default: 4096)")
    parser.add_argument("--min-target-occ", type=int, default=32,
                        help="Warn if target-link occupancy has fewer points (default: 32)")
    parser.add_argument("--transform-tolerance", type=float, default=1e-4,
                        help="Maximum allowed canonicalization error (default: 1e-4)")
    parser.add_argument("--asset-root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Root containing the referenced data/urdfs directory")
    parser.add_argument("--output", type=Path, default=None,
                        help="CSV report path (default: dataset_root/npz_validation_report.csv)")
    args = parser.parse_args()

    if args.expected_count < 0 or min(args.num_point, args.num_point_occ, args.num_point_seg, args.min_point_cloud) < 1:
        parser.error("expected count must be non-negative and sample counts must be positive")
    scenes_dir = args.dataset_root / "scenes"
    if not scenes_dir.is_dir():
        parser.error("scenes directory does not exist: {}".format(scenes_dir))
    files = sorted(scenes_dir.glob("*.npz"))
    if not files:
        parser.error("no .npz files found in {}".format(scenes_dir))

    print("Dataset: {}".format(args.dataset_root))
    print("NPZ files: {}".format(len(files)))
    if args.expected_count > 0:
        difference = args.expected_count - len(files)
        if difference > 0:
            print("COUNT: INCOMPLETE ({} / {}, missing {})".format(
                len(files), args.expected_count, difference))
        elif difference < 0:
            print("COUNT: ABOVE EXPECTED ({} / {}, extra {})".format(
                len(files), args.expected_count, -difference))
        else:
            print("COUNT: COMPLETE ({})".format(args.expected_count))

    rows = []
    for i, path in enumerate(files):
        try:
            row = validate_one(path, args, i)
        except Exception as exc:
            row = empty_row(path)
            row["errors"] = "unexpected validation error: {}: {}".format(type(exc).__name__, exc)
        rows.append(row)
        if row["status"] != "PASS":
            print("[{}] {}".format(row["status"], path.name))
            if row["errors"]:
                print("  ERROR: {}".format(row["errors"]))
            if row["warnings"]:
                print("  WARN:  {}".format(row["warnings"]))
        if (i + 1) % 100 == 0:
            print("Checked {}/{} files...".format(i + 1, len(files)))

    counts = Counter(row["status"] for row in rows)
    object_counts = Counter(row["object_path"] for row in rows if row["object_path"])
    output = args.output or (args.dataset_root / "npz_validation_report.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\n========== SUMMARY ==========")
    print("PASS: {}".format(counts.get("PASS", 0)))
    print("WARN: {}".format(counts.get("WARN", 0)))
    print("FAIL: {}".format(counts.get("FAIL", 0)))
    print("Unique source URDFs: {}".format(len(object_counts)))
    if object_counts:
        print("Most frequently sampled URDFs:")
        for object_path, count in object_counts.most_common(10):
            print("  {:4d}  {}".format(count, object_path))
    print("CSV report: {}".format(output))
    print("============================")

    count_mismatch = args.expected_count > 0 and len(files) != args.expected_count
    if counts.get("FAIL", 0) > 0:
        return 2
    if count_mismatch:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Export checked Shape2Motion scenes to Ditto without changing the source."""
import argparse
import csv
import os
import shutil
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('/hy-tmp/workspace/Ditto-DataGeneration'))
    parser.add_argument('--destination', type=Path, default=Path('/hy-tmp/workspace/Ditto'))
    parser.add_argument('--dry-run', action='store_true', help='Validate reports and show the plan without writing anything')
    parser.add_argument('--hardlink', action='store_true', help='Hard-link NPZs instead of copying (same filesystem; shared file contents)')
    args = parser.parse_args()
    src, dst = args.source.resolve(), args.destination.resolve()
    if src == dst or not src.is_dir() or not dst.is_dir():
        parser.error('Source and destination must be distinct existing project directories')
    src_data, dst_data = src / 'data', dst / 'data'
    src_urdf = src_data / 'urdfs' / 'Shape2Motion'
    dst_urdf = dst_data / 'urdfs' / 'Shape2Motion'
    if not src_urdf.is_dir():
        parser.error('Missing source URDF directory: {}'.format(src_urdf))

    plans = []
    totals = Counter()
    # Validate every report before copying anything.
    for category in ('faucet', 'oven', 'cabinet', 'laptop'):
        for split, suffix in (('train', 'train_1K'), ('val', 'val_50'), ('test', 'test_standard')):
            name = '{}_{}'.format(category, suffix)
            root = src_data / 'Shape2Motion' / name
            target = dst_data / 'Shape2Motion' / name
            report = root / 'npz_validation_report.csv'
            scenes = root / 'scenes'
            if not report.is_file() or not scenes.is_dir():
                raise RuntimeError('Missing report or scenes: {}'.format(root))
            with report.open(newline='', encoding='utf-8-sig') as f:
                reader = csv.DictReader(f)
                if not {'file', 'status'}.issubset(reader.fieldnames or []):
                    raise RuntimeError('Invalid report header: {}'.format(report))
                rows = {}
                for row in reader:
                    filename = row['file']
                    status = row['status'].strip()
                    if not filename or Path(filename).name != filename or not filename.endswith('.npz'):
                        raise RuntimeError('Invalid filename in {}'.format(report))
                    if filename in rows or status not in ('PASS', 'WARN', 'FAIL'):
                        raise RuntimeError('Duplicate filename or unknown status in {}: {}'.format(report, filename))
                    rows[filename] = status
            actual = {p.name for p in scenes.glob('*.npz') if p.is_file()}
            if actual != set(rows):
                raise RuntimeError('{}: report does not match current scenes (unreported={}, missing={}); rerun checker'.format(name, len(actual - set(rows)), len(set(rows) - actual)))
            kept = sorted(n for n, status in rows.items() if status in ('PASS', 'WARN'))
            if not kept:
                raise RuntimeError('{}: no usable samples'.format(name))
            counts = Counter(rows.values())
            if target.exists() or target.is_symlink():
                raise RuntimeError('Destination already exists: {}. Back it up or move it before running; no overwrite.'.format(target))
            print('{:25s} total={:4d} PASS={:4d} WARN={:4d} FAIL={:4d} keep={:4d}'.format(name, len(actual), counts['PASS'], counts['WARN'], counts['FAIL'], len(kept)), flush=True)
            totals[split] += len(kept)
            plans.append((root, target, kept))
    if dst_urdf.exists() or dst_urdf.is_symlink():
        raise RuntimeError('Destination URDF directory already exists: {}. Back it up or move it before running; no overwrite.'.format(dst_urdf))
    print('Kept totals: train={}, val={}, test={}'.format(totals['train'], totals['val'], totals['test']), flush=True)
    size = sum((root / 'scenes' / n).stat().st_size for root, _, names in plans for n in names)
    print('NPZ logical size: {:.2f} GiB (URDF/mesh assets extra)'.format(size / 1024**3), flush=True)
    if args.hardlink and src_data.stat().st_dev != dst.stat().st_dev:
        raise RuntimeError('Hard links require source and destination on the same filesystem; run without --hardlink')
    if args.dry_run:
        print('Dry run complete; no files changed.')
        return

    for root, target, kept in plans:
        out = target / 'scenes'
        out.mkdir(parents=True, exist_ok=False)
        for name in kept:
            original = root / 'scenes' / name
            if args.hardlink:
                os.link(original, out / name)
            else:
                shutil.copy2(original, out / name)
        shutil.copy2(root / 'npz_validation_report.csv', target / 'source_npz_validation_report.csv')
        actual = {p.name for p in out.glob('*.npz')}
        if actual != set(kept):
            raise RuntimeError('Destination verification failed: {}'.format(target))
        print('Exported and verified: {} ({})'.format(target.name, len(actual)), flush=True)

    dst_urdf.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_urdf, dst_urdf)
    print('Copied URDF and mesh assets: {}'.format(dst_urdf), flush=True)
    print('SUCCESS: train={}, val={}, test={}'.format(totals['train'], totals['val'], totals['test']), flush=True)


if __name__ == '__main__':
    main()

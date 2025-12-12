#!/usr/bin/env python3
"""
Reduce the number of classes in an ImageNet-style dataset by selecting a subset of class folders.

This script selects `target_num` classes (or fraction) from the source ImageNet root and copies
or symlinks the selected class directories for the specified splits (train/val) into the
destination root, preserving the directory layout.

Usage examples:
  # dry-run, pick 50% of classes deterministically
  python scripts/reduce_classes_imagenet.py /data/imagenet /data/imagenet_half --fraction 0.5 --dry-run

  # actually copy 500 classes, deterministic sampling
  python scripts/reduce_classes_imagenet.py /data/imagenet /data/imagenet_half --num-classes 500

  # symlink instead of copying to save space
  python scripts/reduce_classes_imagenet.py /data/imagenet /data/imagenet_half --num-classes 500 --symlink

Options:
  --fraction  Fraction of classes to keep (e.g. 0.5). Mutually exclusive with --num-classes.
  --num-classes  Exact number of classes to keep.
  --splits  Which splits to process (default: train val)
  --seed  Deterministic seed for selection
  --dry-run  Print actions without copying/symlinking
  --symlink  Create symlinks to original class folders instead of copying (fast, low-space)
  --extensions  File extensions to include when copying (not used for symlinks)

Notes:
  - Ensures deterministic selection using the provided seed.
  - If symlinking across filesystems is unsupported, symlink creation may fail.
  - Copying large datasets requires sufficient disk space.
"""

import argparse
import os
import random
import shutil
from math import floor


def list_classes(split_dir):
    if not os.path.isdir(split_dir):
        return []
    return sorted([d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))])


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def copy_class_dir(src_class_dir, dst_class_dir, exts=None, dry_run=False):
    if dry_run:
        print(f"DRY RUN: would copy directory {src_class_dir} -> {dst_class_dir}")
        return
    # Use copytree if dst doesn't exist, otherwise copy contents
    print(f"ACTUAL RUN: copying {src_class_dir} -> {dst_class_dir}")
    if not os.path.exists(dst_class_dir):
        shutil.copytree(src_class_dir, dst_class_dir)
    else:
        # copy files into existing dst_class_dir
        for root, _, files in os.walk(src_class_dir):
            rel = os.path.relpath(root, src_class_dir)
            dst_root = os.path.join(dst_class_dir, rel) if rel != '.' else dst_class_dir
            ensure_dir(dst_root)
            for f in files:
                if exts is None or os.path.splitext(f)[1].lower() in exts:
                    shutil.copy2(os.path.join(root, f), os.path.join(dst_root, f))


def symlink_class_dir(src_class_dir, dst_class_dir, dry_run=False):
    if dry_run:
        print(f"DRY RUN: would symlink {dst_class_dir} -> {src_class_dir}")
        return
    ensure_dir(os.path.dirname(dst_class_dir))
    try:
        print(f"ACTUAL RUN: copying {dst_class_dir} -> {src_class_dir}")
        os.symlink(src_class_dir, dst_class_dir)
    except FileExistsError:
        pass


def pick_classes(all_classes, num_to_pick, seed=42):
    rnd = random.Random(seed)
    if num_to_pick >= len(all_classes):
        return list(all_classes)
    # deterministic sample
    return rnd.sample(all_classes, num_to_pick)


def process(src_root, dst_root, splits, num_classes, exts=None, seed=42, dry_run=False, symlink=False):
    overall = {}
    for split in splits:
        src_split = os.path.join(src_root, split)
        dst_split = os.path.join(dst_root, split)
        classes = list_classes(src_split)
        if not classes:
            print(f"Warning: no classes found in {src_split}; skipping split")
            overall[split] = {'available': 0, 'picked': 0}
            continue
        picked = pick_classes(classes, num_classes, seed)
        print(f"Processing split={split}: available_classes={len(classes)}, selected={len(picked)}")
        ensure_dir(dst_split)
        for cls in picked:
            src_class_dir = os.path.join(src_split, cls)
            dst_class_dir = os.path.join(dst_split, cls)
            if symlink:
                symlink_class_dir(src_class_dir, dst_class_dir, dry_run=dry_run)
            else:
                copy_class_dir(src_class_dir, dst_class_dir, exts=exts, dry_run=dry_run)
        overall[split] = {'available': len(classes), 'picked': len(picked), 'classes': picked}
    return overall


def main():
    p = argparse.ArgumentParser(description='Reduce ImageNet classes by selecting a subset of class folders')
    p.add_argument('src_root', help='Source ImageNet root (contains train/val)')
    p.add_argument('dst_root', help='Destination root to create')
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--fraction', type=float, help='Fraction of classes to keep (e.g. 0.5)')
    group.add_argument('--num-classes', type=int, dest='num_classes', help='Number of classes to keep')
    p.add_argument('--splits', nargs='+', default=['train','val'], help='Splits to process (default: train val)')
    p.add_argument('--extensions', nargs='*', help='File extensions to include when copying (e.g. .JPEG .jpg). Ignored for symlink')
    p.add_argument('--seed', type=int, default=42, help='Random seed for deterministic selection')
    p.add_argument('--dry-run', action='store_true', help='Print actions without copying/symlinking')
    p.add_argument('--symlink', action='store_true', help='Create symlinks instead of copying files')
    args = p.parse_args()

    if args.extensions:
        exts = {e.lower() if e.startswith('.') else f'.{e.lower()}' for e in args.extensions}
    else:
        exts = None

    # determine available classes from the first split
    first_split_dir = os.path.join(args.src_root, args.splits[0])
    available = list_classes(first_split_dir)
    print(f"Found {len(available)} classes in {first_split_dir}")
    print(f"Top 10 classes: {available[:10]}")
    if not available:
        raise SystemExit(f"No classes found in {first_split_dir}")
    total = len(available)
    if args.num_classes is not None:
        num_to_pick = args.num_classes
    else:
        frac = args.fraction
        if not (0.0 < frac <= 1.0):
            raise SystemExit("--fraction must be in (0.0, 1.0]")
        num_to_pick = max(1, floor(total * frac))

    if num_to_pick > total:
        raise SystemExit(f"Requested {num_to_pick} classes but only {total} available")

    print(f"Selecting {num_to_pick} classes out of {total} (seed={args.seed})")
    os.makedirs(args.dst_root, exist_ok=True)
    summary = process(args.src_root, args.dst_root, args.splits, num_to_pick, exts=exts, seed=args.seed, dry_run=args.dry_run, symlink=args.symlink)
    print('\nSummary:')
    for split, info in summary.items():
        print(f"  {split}: available={info['available']}, picked={info['picked']}")


if __name__ == '__main__':
    main()

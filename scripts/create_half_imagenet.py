#!/usr/bin/env python3
"""
Create a reduced ImageNet-style dataset that uses half of the images from each class.

Usage example:
  python scripts/create_half_imagenet.py \
    /shared/rc/nlagent/btn6364/data/imagenet \
    /shared/rc/nlagent/btn6364/data/imagenet_half \
    --splits train val --seed 42 --dry-run

This script expects ImageNet layout where each split (train/val) contains class subfolders
(e.g. /.../imagenet/train/n01440764/*.JPEG and /.../imagenet/val/n01440764/*.JPEG).

Behavior:
- For each class folder, pick floor(N/2) files deterministically (using --seed) and copy them to
  the destination preserving the class subfolder structure.
- Supports --dry-run to print actions without copying.
- You can pass --extensions to filter file types (e.g. .JPEG .jpg .png). By default all files are used.

Note: copying the entire dataset can take a long time and a lot of disk space. Ensure the destination
has sufficient room before running without --dry-run.
"""

import argparse
import os
import shutil
import random
from math import floor


def copy_half_class(src_class_dir, dst_class_dir, exts, rnd, dry_run=False):
    # gather files
    entries = [f for f in sorted(os.listdir(src_class_dir)) if os.path.isfile(os.path.join(src_class_dir, f))]
    if exts is not None:
        entries = [f for f in entries if os.path.splitext(f)[1].lower() in exts]

    n = len(entries)
    if n == 0:
        return 0, 0

    k = n // 2  # floor-half
    # deterministic sample
    chosen = set(rnd.sample(entries, k)) if k > 0 else set()

    if not dry_run:
        os.makedirs(dst_class_dir, exist_ok=True)

    copied = 0
    for fn in entries:
        src_path = os.path.join(src_class_dir, fn)
        dst_path = os.path.join(dst_class_dir, fn)
        if fn in chosen:
            if dry_run:
                print(f"DRYRUN: would copy {src_path} -> {dst_path}")
            else:
                shutil.copy2(src_path, dst_path)
            copied += 1
    return n, copied


def process_split(src_root, dst_root, split, exts=None, seed=42, dry_run=False):
    src_split = os.path.join(src_root, split)
    dst_split = os.path.join(dst_root, split)
    if not os.path.isdir(src_split):
        print(f"Warning: split directory not found: {src_split}. Skipping.")
        return {}

    rnd = random.Random(seed)
    stats = {}
    classes = [d for d in sorted(os.listdir(src_split)) if os.path.isdir(os.path.join(src_split, d))]
    for cls in classes:
        src_class_dir = os.path.join(src_split, cls)
        dst_class_dir = os.path.join(dst_split, cls)
        total, copied = copy_half_class(src_class_dir, dst_class_dir, exts, rnd, dry_run=dry_run)
        stats[cls] = {'total': total, 'copied': copied}
        print(f"{split}/{cls}: total={total}, copied={copied}")
    return stats


def main():
    p = argparse.ArgumentParser(description='Create a half-size ImageNet dataset by copying floor(N/2) files per class')
    p.add_argument('src_root', help='Path to original imagenet root (contains train/val)')
    p.add_argument('dst_root', help='Path to destination folder to create (will be created)')
    p.add_argument('--splits', nargs='+', default=['train','val'], help='Splits to process (default: train val)')
    p.add_argument('--extensions', nargs='*', help='File extensions to include, e.g. .JPEG .jpg .png (default: all)')
    p.add_argument('--seed', type=int, default=42, help='Random seed for deterministic sampling')
    p.add_argument('--dry-run', action='store_true', help='Show actions without copying files')
    args = p.parse_args()

    exts = None
    if args.extensions:
        exts = {e.lower() if e.startswith('.') else f'.{e.lower()}' for e in args.extensions}

    os.makedirs(args.dst_root, exist_ok=True)

    overall = {}
    for split in args.splits:
        stats = process_split(args.src_root, args.dst_root, split, exts=exts, seed=args.seed, dry_run=args.dry_run)
        overall[split] = stats

    print('\nDone.')

if __name__ == '__main__':
    main()

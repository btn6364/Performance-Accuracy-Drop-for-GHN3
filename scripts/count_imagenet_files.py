#!/usr/bin/env python3
"""
Count files per class for ImageNet-style dataset layout.

Usage examples:
  python scripts/count_imagenet_files.py /path/to/imagenet --splits train val
  python scripts/count_imagenet_files.py /data/imagenet --extensions .jpg .png --json out.json

This script prints per-class counts and totals for each split.
"""
import argparse
import os
import json
from collections import defaultdict


def count_files_in_split(root, split, exts=None):
    split_dir = os.path.join(root, split)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    per_class = defaultdict(int)
    total = 0

    # Expect class subfolders under split_dir
    for entry in sorted(os.listdir(split_dir)):
        class_dir = os.path.join(split_dir, entry)
        if not os.path.isdir(class_dir):
            continue
        class_count = 0
        for root_dir, _, files in os.walk(class_dir):
            for fn in files:
                if exts is None or os.path.splitext(fn)[1].lower() in exts:
                    class_count += 1
        per_class[entry] = class_count
        total += class_count

    return per_class, total


def main():
    p = argparse.ArgumentParser(description='Count files per class in ImageNet-style folders')
    p.add_argument('imagenet_root', help='Path to the imagenet folder (contains train/val)')
    p.add_argument('--splits', nargs='+', default=['train', 'val'], help='Splits to count (default: train val)')
    p.add_argument('--extensions', nargs='*', help='File extensions to include, e.g. .jpg .png (default: all)')
    p.add_argument('--json', help='Write output to JSON file')
    args = p.parse_args()

    exts = None
    if args.extensions:
        exts = {e.lower() if e.startswith('.') else f'.{e.lower()}' for e in args.extensions}

    out = {}
    for split in args.splits:
        try:
            per_class, total = count_files_in_split(args.imagenet_root, split, exts)
        except FileNotFoundError as e:
            print(e)
            continue
        print(f"\nSplit: {split} — {len(per_class)} classes, {total} files total")
        # Print a few classes and counts
        for cls, cnt in sorted(per_class.items(), key=lambda x: x[0]):
            print(f"  {cls}: {cnt}")
        out[split] = {'total_files': total, 'num_classes': len(per_class), 'per_class': per_class}

    if args.json:
        # convert defaultdicts to plain dicts
        json_safe = {k: {'total_files': v['total_files'], 'num_classes': v['num_classes'], 'per_class': dict(v['per_class'])} for k, v in out.items()}
        with open(args.json, 'w') as f:
            json.dump(json_safe, f, indent=2)
        print(f"\nWrote JSON output to {args.json}")


if __name__ == '__main__':
    main()

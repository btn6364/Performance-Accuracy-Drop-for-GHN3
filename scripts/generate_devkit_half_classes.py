#!/usr/bin/env python3
"""
Create ILSVRC2012_devkit_t12.tar.gz for the imagenet_half_classes dataset.

Produces top-level files: wnids.txt, synset_words.txt, train.txt, val.txt, meta.json, README.txt
The tar.gz does NOT include image files (matches standard devkit packaging).
"""
import argparse
import os
import json
import tarfile
from typing import Dict, List, Optional, Tuple

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp', '.JPG', '.JPEG', '.PNG'}

def is_image(fn: str) -> bool:
    return os.path.splitext(fn)[1].lower() in IMG_EXTS

def list_wnid_dirs(base: str) -> List[str]:
    if not os.path.isdir(base):
        return []
    return sorted([d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))])

def read_synset_words(orig_devkit: Optional[str]) -> Dict[str,str]:
    # Try to read synset_words.txt from original devkit if provided
    mapping: Dict[str,str] = {}
    if not orig_devkit:
        return mapping
    p = os.path.join(orig_devkit, 'synset_words.txt')
    if os.path.isfile(p):
        with open(p, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.rstrip('\n')
                if not line:
                    continue
                parts = line.split(None, 1)
                if len(parts) == 1:
                    mapping[parts[0]] = parts[0]
                else:
                    mapping[parts[0]] = parts[1]
    else:
        # try meta.json keys
        p2 = os.path.join(orig_devkit, 'meta.json')
        if os.path.isfile(p2):
            try:
                j = json.load(open(p2, 'r', encoding='utf-8'))
                for key in ('synset_words', 'wnid_to_words', 'wnid_to_name'):
                    if key in j and isinstance(j[key], dict):
                        for k,v in j[key].items():
                            mapping[k] = v
                        return mapping
            except Exception:
                pass
    return mapping

def read_val_map(val_map_file: Optional[str]) -> Dict[str,str]:
    # Expect lines: image.jpg wnid  OR image.jpg,wnid
    mapping: Dict[str,str] = {}
    if not val_map_file or not os.path.isfile(val_map_file):
        return mapping
    with open(val_map_file, 'r', encoding='utf-8') as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if ',' in s:
                img, wnid = [p.strip() for p in s.split(',',1)]
            else:
                parts = s.split()
                if len(parts) < 2:
                    continue
                img, wnid = parts[0], parts[1]
            mapping[img] = wnid
    return mapping

def collect(data_dir: str, val_map_file: Optional[str]) -> Tuple[List[str], Dict[str,int], List[Tuple[str,int]], List[Tuple[str,Optional[int]]], bool]:
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')

    train_wnids = list_wnid_dirs(train_dir)
    val_wnids = list_wnid_dirs(val_dir)
    wnids = sorted(set(train_wnids) | set(val_wnids))
    if not wnids:
        raise SystemExit(f"No wnid subfolders found in train/ or val/ under {data_dir}")

    wnid_to_label = {w: i+1 for i,w in enumerate(wnids)}  # 1-based labels

    # collect train entries and counts
    train_entries: List[Tuple[str,int]] = []
    wnid_counts: Dict[str,int] = {}
    for wnid in wnids:
        p = os.path.join(train_dir, wnid)
        if os.path.isdir(p):
            files = sorted([f for f in os.listdir(p) if os.path.isfile(os.path.join(p,f)) and is_image(f)])
        else:
            files = []
        wnid_counts[wnid] = len(files)
        for fn in files:
            train_entries.append((os.path.join('train', wnid, fn), wnid_to_label[wnid]))

    # collect val entries
    val_entries: List[Tuple[str,Optional[int]]] = []
    val_has_subdirs = os.path.isdir(val_dir) and any(os.path.isdir(os.path.join(val_dir, x)) for x in os.listdir(val_dir)) if os.path.isdir(val_dir) else False
    val_map = read_val_map(val_map_file)

    if os.path.isdir(val_dir):
        if val_has_subdirs:
            for wnid in sorted(os.listdir(val_dir)):
                p = os.path.join(val_dir, wnid)
                if not os.path.isdir(p):
                    continue
                for fn in sorted(os.listdir(p)):
                    if os.path.isfile(os.path.join(p,fn)) and is_image(fn):
                        val_entries.append((os.path.join('val', wnid, fn), wnid_to_label.get(wnid)))
        else:
            for fn in sorted(os.listdir(val_dir)):
                if os.path.isfile(os.path.join(val_dir,fn)) and is_image(fn):
                    mapped_wnid = val_map.get(fn)
                    label = wnid_to_label.get(mapped_wnid) if mapped_wnid else None
                    val_entries.append((os.path.join('val', fn), label))

    return wnids, wnid_counts, train_entries, val_entries, val_has_subdirs

def write_devkit(outdir: str, wnids: List[str], wnid_counts: Dict[str,int],
                 train_entries: List[Tuple[str,int]], val_entries: List[Tuple[str,Optional[int]]],
                 val_has_subdirs: bool, synmap: Dict[str,str], description: Optional[str]) -> None:
    os.makedirs(outdir, exist_ok=True)

    # wnids.txt
    with open(os.path.join(outdir, 'wnids.txt'), 'w', encoding='utf-8') as f:
        for w in wnids:
            f.write(w + '\n')

    # synset_words.txt
    with open(os.path.join(outdir, 'synset_words.txt'), 'w', encoding='utf-8') as f:
        for w in wnids:
            human = synmap.get(w, f"{w}")
            f.write(f"{w} {human}\n")

    # train.txt
    with open(os.path.join(outdir, 'train.txt'), 'w', encoding='utf-8') as f:
        for path, label in train_entries:
            f.write(f"{path} {label}\n")

    # val.txt
    with open(os.path.join(outdir, 'val.txt'), 'w', encoding='utf-8') as f:
        if val_has_subdirs:
            for path, label in val_entries:
                # label should be present
                if label is None:
                    f.write(f"{path}\n")
                else:
                    f.write(f"{path} {label}\n")
        else:
            for path, label in val_entries:
                if label is None:
                    f.write(f"{path}\n")
                else:
                    f.write(f"{path} {label}\n")

    # meta.json
    meta = {
        "description": description or "ILSVRC2012 devkit (reduced classes)",
        "wnids": wnids,
        "wnid_to_label": {w: i+1 for i,w in enumerate(wnids)},
        "wnid_counts": wnid_counts,
        "total_train_images": sum(wnid_counts.values()),
        "val_has_subdirs": val_has_subdirs,
        "total_val_images": len(val_entries)
    }
    with open(os.path.join(outdir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)

    # README.txt
    with open(os.path.join(outdir, 'README.txt'), 'w', encoding='utf-8') as f:
        f.write("ILSVRC2012_devkit_t12 generated for reduced ImageNet (half classes)\n")
        f.write("Files included:\n")
        f.write(" - wnids.txt\n - synset_words.txt\n - train.txt\n - val.txt\n - meta.json\n - README.txt\n")
        f.write("\nNote: this tarball contains only devkit metadata files; image files are NOT included.\n")

def make_tar(outdir: str, tarname: str) -> str:
    parent = os.path.dirname(outdir) or '.'
    tarpath = os.path.join(parent, tarname)
    with tarfile.open(tarpath, "w:gz") as tar:
        for name in ['wnids.txt', 'synset_words.txt', 'train.txt', 'val.txt', 'meta.json', 'README.txt']:
            fp = os.path.join(outdir, name)
            if os.path.exists(fp):
                tar.add(fp, arcname=name)
    return tarpath

def main():
    p = argparse.ArgumentParser(description="Create ILSVRC2012_devkit_t12.tar.gz for imagenet_half_classes")
    p.add_argument('--data', required=True, help="path to imagenet_half_classes (contains train/ and val/)")
    p.add_argument('--outdir', required=True, help="output directory to write devkit files")
    p.add_argument('--tarname', default='ILSVRC2012_devkit_t12.tar.gz', help="tar.gz filename created next to outdir")
    p.add_argument('--orig-devkit', default=None, help="optional path to original devkit to reuse synset_words")
    p.add_argument('--val-map', default=None, help="optional mapping file for flat val: image.jpg wnid")
    p.add_argument('--description', default=None, help="optional description text for meta.json")
    args = p.parse_args()

    synmap = read_synset_words(args.orig_devkit) if args.orig_devkit else {}
    wnids, wnid_counts, train_entries, val_entries, val_has_subdirs = collect(args.data, args.val_map)
    write_devkit(args.outdir, wnids, wnid_counts, train_entries, val_entries, val_has_subdirs, synmap, args.description)
    tarpath = make_tar(args.outdir, args.tarname)

    print("Devkit files written to:", args.outdir)
    print("Packed tar.gz:", tarpath)
    print("Classes:", len(wnids))
    print("Train images:", sum(wnid_counts.values()))
    print("Val images:", len(val_entries))

if __name__ == '__main__':
    main()
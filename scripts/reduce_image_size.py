#!/usr/bin/env python3
"""
Downscale images by half (width and height) under train/ and val/ folders.

Usage examples:
# write output to separate folder
python3 reduce_image_size.py --src /shared/rc/nlagent/btn6364/data/imagenet_original --dst /shared/rc/nlagent/btn6364/data/imagenet_original_downscaled --workers 8

# overwrite originals in-place (recommended to backup first)
python3 reduce_image_size.py --src /shared/rc/nlagent/btn6364/data/imagenet_original --inplace --workers 4
"""
from __future__ import annotations
import argparse
import os
import sys
from multiprocessing import Pool
from functools import partial
from pathlib import Path
from typing import Iterable, Tuple, Optional

try:
    from PIL import Image, ImageFile, ImageOps
except Exception:
    print("Pillow is required. Install with: pip install pillow", file=sys.stderr)
    raise

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp', '.gif', '.JPG', '.JPEG', '.PNG'}

def find_images(root: str, subfolders: Iterable[str] = ('train', 'val')) -> Iterable[Path]:
    rootp = Path(root)
    for sub in subfolders:
        base = rootp / sub
        if not base.is_dir():
            continue
        for p in base.rglob('*'):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                yield p

def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

def process_image(p: Path, src_root: Path, dst_root: Path, inplace: bool, quality: int) -> Tuple[str, Optional[str]]:
    try:
        rel = p.relative_to(src_root)
        if inplace:
            out_path = p.with_suffix(p.suffix + '.tmp_downscale')
            ensure_parent(out_path)
        else:
            out_path = dst_root / rel
            ensure_parent(out_path)

        with Image.open(p) as im:
            # fix orientation using EXIF, then compute new size
            try:
                im = ImageOps.exif_transpose(im)
            except Exception:
                pass
            w, h = im.size
            new_w = max(1, w // 2)
            new_h = max(1, h // 2)
            # use high-quality resampling
            im = im.resize((new_w, new_h), resample=Image.LANCZOS)

            # preserve format
            fmt = im.format or p.suffix.replace('.', '').upper()
            save_kwargs = {}
            if fmt.upper() in ('JPEG', 'JPG'):
                save_kwargs.update(dict(quality=quality, optimize=True))
                # convert modes not allowed by JPEG
                if im.mode in ('RGBA', 'LA', 'P'):
                    im = im.convert('RGB')
            # for PNG we can keep defaults

            im.save(out_path, format=fmt, **save_kwargs)

        if inplace:
            # replace original
            tmp = out_path
            target = p
            tmp.replace(target)
        return (str(p), None)
    except Exception as e:
        return (str(p), str(e))

def worker_init():
    # ignore SIGINT in worker so main can handle KeyboardInterrupt cleanly
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)

def main():
    ap = argparse.ArgumentParser(description="Downscale ImageNet images by half (preserve folder layout).")
    ap.add_argument('--src', required=True, help="path to original imagenet root (contains train/ and val/)")
    ap.add_argument('--dst', default=None, help="output root (if omitted and --inplace not set, creates <src>_downscaled)")
    ap.add_argument('--inplace', action='store_true', help="overwrite images in-place (backup recommended)")
    ap.add_argument('--workers', type=int, default=4, help="number of parallel workers")
    ap.add_argument('--quality', type=int, default=95, help="JPEG quality for saved JPEGs (1-100)")
    args = ap.parse_args()

    src_root = Path(args.src).resolve()
    if not src_root.is_dir():
        print("src must be an existing directory", file=sys.stderr)
        sys.exit(1)

    if args.inplace:
        dst_root = src_root
    else:
        if args.dst:
            dst_root = Path(args.dst).resolve()
        else:
            dst_root = src_root.parent / (src_root.name + '_downscaled')
        dst_root.mkdir(parents=True, exist_ok=True)

    images = list(find_images(str(src_root), ('train', 'val')))
    if not images:
        print("No images found under train/ or val/ in", src_root, file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(images)} images. workers={args.workers} inplace={args.inplace} dst={dst_root}")
    fn = partial(process_image, src_root=src_root, dst_root=dst_root, inplace=args.inplace, quality=args.quality)

    errors = []
    try:
        if args.workers == 1:
            for p in images:
                fname, err = fn(p)
                if err:
                    errors.append((fname, err))
        else:
            with Pool(processes=args.workers, initializer=worker_init) as pool:
                for fname, err in pool.imap_unordered(fn, images, chunksize=32):
                    if err:
                        errors.append((fname, err))
    except KeyboardInterrupt:
        print("Interrupted by user, exiting.", file=sys.stderr)
        sys.exit(1)

    if errors:
        print(f"Completed with {len(errors)} errors. Sample:")
        for f, e in errors[:10]:
            print(f"{f}: {e}")
        sys.exit(2)
    else:
        print("All images processed successfully.")

if __name__ == '__main__':
    main()
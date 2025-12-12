#!/usr/bin/env python3
"""
Plot top1 and top5 validation accuracy per epoch from a simple 'val_accuracy.txt' format.

Expected input lines like:
  epoch=0:top1=0.1363,top5=0.6731

Produces a PNG saved to figs/val_accuracy.png by default.
"""
import argparse
import re
import os
import matplotlib.pyplot as plt


def parse_file(path):
    epochs = []
    top1 = []
    top5 = []
    pattern = re.compile(r'epoch=(\d+):top1=([0-9.]+),top5=([0-9.]+)')
    with open(path, 'r') as f:
        for line in f:
            m = pattern.search(line)
            if not m:
                continue
            e = int(m.group(1))
            t1 = float(m.group(2))
            t5 = float(m.group(3))
            epochs.append(e)
            top1.append(t1)
            top5.append(t5)
    return epochs, top1, top5


def plot(epochs, top1, top5, out_path, title=None):
    plt.figure(figsize=(8,5))
    plt.plot(epochs, top1, marker='o', label='top1')
    plt.plot(epochs, top5, marker='o', label='top5')
    plt.xlabel('epoch')
    plt.ylabel('accuracy (%)')
    plt.title(title or 'Validation accuracy per epoch')
    plt.grid(True)
    plt.legend()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200)
    print(f'Saved figure to {out_path}')


def main():
    p = argparse.ArgumentParser(description='Plot val accuracy per epoch')
    p.add_argument('--input', help='Path to val_accuracy.txt')
    p.add_argument('--out', default='figs/val_accuracy.png', help='Output png path')
    p.add_argument('--name', default=None, help='Optional name for the graph; used in the plot title and as default output filename when --out is left as default')
    args = p.parse_args()
    epochs, top1, top5 = parse_file(args.input)
    if not epochs:
        print('No data parsed from', args.input)
        return

    out_path = args.out
    if args.name is not None and args.out == 'figs/val_accuracy.png':
        out_path = os.path.join('figs', f"{args.name}.png")

    title = f"Validation accuracy per epoch" if args.name is None else f"Validation accuracy — {args.name}"
    plot(epochs, top1, top5, out_path, title=title)

if __name__ == '__main__':
    main()

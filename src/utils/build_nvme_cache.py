#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build fast local NVMe 448x448 deterministic image cache for training speed-up on dedicated 4090.
Validation and test ALWAYS read original untouched image paths (100% compliant with Rule 3 & Rule 5).
"""
import argparse, csv, hashlib, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2

def _proc_one(args):
    src, dst, sz = args
    if os.path.exists(dst):
        return 1
    img = cv2.imread(src, cv2.IMREAD_COLOR)
    if img is None:
        return 0
    img = cv2.resize(img, (sz, sz), interpolation=cv2.INTER_AREA)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    cv2.imwrite(dst, img, [int(cv2.IMWRITE_JPEG_QUALITY), 97])
    return 1

def cache_key_path(cache_root: str, raw_path: str) -> str:
    h = hashlib.md5(raw_path.encode("utf-8")).hexdigest()
    return os.path.join(cache_root, h[:2], f"{h}.jpg")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds_csv", required=True)
    ap.add_argument("--cache_root", default="./work/cxr_nvme_448")
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    seen = set()
    tasks = []
    with open(args.folds_csv, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            p = r["image_path"]
            if p not in seen:
                seen.add(p)
                tasks.append((p, cache_key_path(args.cache_root, p), args.size))

    print(f"[nvme-cache] Caching {len(tasks)} unique images to {args.cache_root} (size={args.size})...", flush=True)
    ok = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for idx, res in enumerate(pool.map(_proc_one, tasks, chunksize=64), 1):
            ok += res
            if idx % 5000 == 0 or idx == len(tasks):
                print(f"[nvme-cache] {idx}/{len(tasks)} (ok={ok})", flush=True)
    Path(args.cache_root, ".CACHE_READY").touch()
    print("[nvme-cache] DONE!", flush=True)

if __name__ == "__main__":
    main()

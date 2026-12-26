
import csv, json, os, shutil, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
cv2.setNumThreads(1)

FOLDS_CSV = "./work/work/dev_folds_full.csv"
OUT_PACK = Path("/dev/shm/cxr_all_768.pack")
OUT_IDX = Path("./work/persist/cxr_all_768_idx.json")
PERSIST_PACK = Path("./work/persist/cxr_all_768.pack")

def encode_one(path_s: str):
    img = cv2.imread(path_s, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return path_s, None
    h, w = img.shape[:2]
    if h != 768 or w != 768:
        interp = cv2.INTER_AREA if (h >= 768 and w >= 768) else cv2.INTER_CUBIC
        img = cv2.resize(img, (768, 768), interpolation=interp)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    if not ok:
        return path_s, None
    return path_s, buf.tobytes()

def main():
    t0 = time.perf_counter()
    rows = list(csv.DictReader(open(FOLDS_CSV, encoding="utf-8-sig")))
    paths = sorted({r["image_path"] for r in rows})
    print(f"[768-PACK] Encoding {len(paths):,} raw CXRs -> 768x768 grayscale JPEG q=93 on 16 workers...", flush=True)
    idx = {}
    bad = 0
    off = 0
    tmp_p = Path("/dev/shm/cxr_all_768.pack.tmp")
    with open(tmp_p, "wb") as wf, ProcessPoolExecutor(max_workers=16) as ex:
        for i, (ps, raw) in enumerate(ex.map(encode_one, paths, chunksize=64), 1):
            if raw is None:
                bad += 1
                continue
            wf.write(raw)
            idx[ps] = [off, len(raw)]
            off += len(raw)
            if i % 10000 == 0 or i == len(paths):
                print(f"  [768-PACK] {i:,}/{len(paths):,} ({off/1e9:.2f} GB, bad={bad}, {time.perf_counter()-t0:.1f}s)", flush=True)
    assert bad == 0 and len(idx) == len(paths), f"BAD={bad}, len={len(idx)} != {len(paths)}"
    tmp_p.rename(OUT_PACK)
    OUT_IDX.write_text(json.dumps(idx), encoding="utf-8")
    shutil.copy2(OUT_PACK, PERSIST_PACK)
    # Symlink into ./work/work/
    for name, src in [("cxr_all_768.pack", OUT_PACK), ("cxr_all_768_idx.json", OUT_IDX)]:
        dst = Path("./work/work") / name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src)
    print(f"[768-PACK DONE] {len(idx):,} images, {off/1e9:.2f} GB in {time.perf_counter()-t0:.1f}s! Persisted to {PERSIST_PACK}", flush=True)

if __name__ == "__main__":
    main()

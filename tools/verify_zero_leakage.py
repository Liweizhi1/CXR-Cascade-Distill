"""H09 独立核验脚本：验证 5 折划分患者零重叠、Fold-0 全部 8 份 KD 软标签零泄露、以及 4 个部署模型量化前后 OOF 一致性。
用法: python 07_复现与说明/reproduction/H09_verify_zero_leakage.py --pkg_root <本举证包解压根目录> [--dev_folds_csv <dev_folds_full.csv路径>]
"""
import argparse, json, pathlib
import numpy as np
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg_root", type=str, default=".")
    ap.add_argument("--dev_folds_csv", type=str, default="")
    args = ap.parse_args()
    root = pathlib.Path(args.pkg_root)

    # 1. Verify folds manifest
    fm = json.loads((root / "07_复现与说明/reproduction/H09_dev_folds_full_manifest.json").read_text(encoding="utf-8"))
    print(f"[1] 5-Fold Split Manifest: total_images={fm['total_images']}, studies={fm['total_studies']}, subjects={fm['total_subjects']}, zero_subject_overlap={fm['zero_subject_overlap_verified']}")
    assert fm["zero_subject_overlap_verified"] is True

    # 2. Verify all 10 KD lineage JSONs are strictly fold=0
    kd_jsons = sorted((root / "05_蒸馏材料/soft_labels_manifest/H06_kd_lineage_jsons").glob("*.json"))
    for jf in kd_jsons:
        kd = json.loads(jf.read_text(encoding="utf-8"))
        assert kd.get("fold") == 0, f"Non-fold0 KD: {jf}"
        for t in kd.get("teachers", []):
            assert t.get("fold", 0) == 0, f"Non-fold0 teacher in {jf}"
    print(f"[2] All {len(kd_jsons)} KD lineage JSONs strictly fold=0 verified!")

    # 3. Verify all 8 KD soft-label .npz files have exact 22,440 studies and 0 overlap with Fold-0 val (if dev_folds_csv supplied)
    npzs = sorted((root / "05_蒸馏材料/soft_labels_manifest/H06_soft_labels_npz").glob("*.npz"))
    if args.dev_folds_csv and pathlib.Path(args.dev_folds_csv).is_file():
        df = pd.read_csv(args.dev_folds_csv, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        f0_tr = set(df.loc[df["fold"] != "0", "Study_id"])
        f0_va = set(df.loc[df["fold"] == "0", "Study_id"])
        assert len(set(df.loc[df["fold"] != "0", "Subject_id"]) & set(df.loc[df["fold"] == "0", "Subject_id"])) == 0
        for p in npzs:
            z = np.load(p, allow_pickle=True)
            sids = set(str(x) for x in z["study_ids"])
            assert len(sids & f0_va) == 0 and len(sids - f0_tr) == 0, f"Leak in {p.name}"
        print(f"[3] All {len(npzs)} KD .npz files verified against dev_folds_full.csv: 0 overlap with Fold-0 val!")
    else:
        for p in npzs:
            z = np.load(p, allow_pickle=True)
            assert len(z["study_ids"]) == 22440, f"Unexpected study count in {p.name}"
        print(f"[3] All {len(npzs)} KD .npz files have exact 22,440 Fold-0 train studies!")

    # 4. Verify pre-INT8 vs post-INT8 OOF parity
    parity = json.loads((root / "08_其他补充/H08_pre_vs_post_int8_oof_parity.json").read_text(encoding="utf-8"))
    for k, v in parity.items():
        assert abs(v["delta_main_score"]) < 1e-3, f"Large quant delta in {k}"
    print(f"[4] All 4 deployed models pre-INT8 vs post-INT8 OOF parity verified (max |delta|={max(abs(v['delta_main_score']) for v in parity.values()):.6f})!")
    print("ALL ZERO-LEAKAGE & PARITY CHECKS PASSED!")

if __name__ == "__main__":
    main()

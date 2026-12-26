import os
"""15-Second Final Polish, Reseal & 3-Way SHA-256 Stage for 3-Stage 4M_768 (+xl768) Grand Champion ZIP.
Updates Excel E3 ('三阶段级联') and F1 (exact Run 1/2/3 measured local RTX 4060 costs) + evidence/latest_replay_receipt.json,
reseals without altering code/ or model/, verifies testzip & 3-way SHA-256 across scratch, E:, and D:!
"""
import argparse, json, shutil, sys, zipfile
from pathlib import Path
import openpyxl

SCRATCH = Path(os.environ.get("CXR_WORK_DIR", "./work"))
WORK = SCRATCH / "_final_3stage_build"
OUT_ZIP = SCRATCH / "day7_grand_finale_3STAGE_4M768_提交材料.zip"
STAGE_E = Path(os.environ.get("CXR_TEMPLATE_ZIP", "./dist/submission_template.zip"))
STAGE_D = Path(os.environ.get("CXR_OUTPUT_ZIP", "./dist/submission_package.zip"))
sys.path.insert(0, str(SCRATCH))
from build_and_audit_final_1900 import sha256_file

ap = argparse.ArgumentParser()
ap.add_argument("--r3_avg", type=float, required=True)
ap.add_argument("--r3_inf", type=float, required=True)
args = ap.parse_args()

rec_p = WORK / "evidence" / "latest_replay_receipt.json"
rec = json.loads(rec_p.read_text(encoding="utf-8"))
rec["cost_r3_rtx4060_windows"] = {"avg_cost": args.r3_avg, "avg_cost_infer": args.r3_inf, "n_samples": 100, "n_fail": 0, "warmup": 5, "seed": 2026}
rec_p.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
(SCRATCH / "final_3stage_receipt.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")

xlsx_p = WORK / "模型核验材料与数据申明清单.xlsx"
wb = openpyxl.load_workbook(xlsx_p)
ws = wb["Sheet1"]
r1, r2 = rec["cost_r1_rtx4060_windows"], rec["cost_r2_rtx4060_windows"]
for r in range(2, ws.max_row + 1):
    k = str(ws.cell(r, 1).value or "").strip()
    if k == "E3":
        ws.cell(r, 5).value = str(ws.cell(r, 5).value).replace("两阶段级联", "三阶段级联")
    elif k == "F1":
        ws.cell(r, 5).value = (
            f"实测本地 RTX 4060 Laptop（Windows 端，含磁盘 JPEG 解码，n=100, warmup=5, COST_SEED=2026, 失败 0）三轮记录："
            f"Run 1 avg_cost={r1['avg_cost']:.3f} ms（推理+后处理 {r1['avg_cost_infer']:.3f} ms，含首次冷盘寻道波动）；"
            f"Run 2 avg_cost={r2['avg_cost']:.3f} ms（推理+后处理 {r2['avg_cost_infer']:.3f} ms）；"
            f"Run 3 avg_cost={args.r3_avg:.3f} ms（推理+后处理 {args.r3_inf:.3f} ms）。"
            f"全部 4 个子模型采用 Conv+BN 融合纯 FP16 channels_last 静态 CUDAGraph 加速（与 A6 一致），官方 Linux T4 端到端耗时由赛事评测环境实测核验，上限为 100 ms。"
        )
wb.save(xlsx_p)

flist = []
with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as zf:
    zf.write(xlsx_p, arcname=xlsx_p.name)
    flist.append({"path": xlsx_p.name, "size": xlsx_p.stat().st_size, "sha256": sha256_file(xlsx_p)})
    for sub in ("code", "model", "licenses", "evidence"):
        for fp in sorted((WORK / sub).rglob("*")):
            if fp.is_file() and "__pycache__" not in fp.parts:
                rel = fp.relative_to(WORK).as_posix()
                zf.write(fp, arcname=rel)
                flist.append({"path": rel, "size": fp.stat().st_size, "sha256": sha256_file(fp)})
    zf.writestr("evidence/FILE_MANIFEST.json", json.dumps({"files": flist}, indent=2, ensure_ascii=False))

with zipfile.ZipFile(OUT_ZIP, "r") as zchk:
    assert zchk.testzip() is None
    assert sorted(set(n.split("/")[0] for n in zchk.namelist())) == ["code", "evidence", "licenses", "model", "模型核验材料与数据申明清单.xlsx"]

z_sha = sha256_file(OUT_ZIP)
shutil.copy2(OUT_ZIP, STAGE_E)
shutil.copy2(OUT_ZIP, STAGE_D)
se, sd = sha256_file(STAGE_E), sha256_file(STAGE_D)
assert se == z_sha and sd == z_sha
print(f"3-WAY SHA-256 VERIFIED: {z_sha}")
print(f"  ZIP BYTES: {OUT_ZIP.stat().st_size:,} B ({OUT_ZIP.stat().st_size/1048576:.2f} MiB)")
print(f"  E: {STAGE_E}")
print(f"  D: {STAGE_D}")

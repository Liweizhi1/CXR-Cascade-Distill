"""Optional launcher: preserves Gemini trainer, replaces only tested AP/Gate."""
import ast
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
ROOT=Path("./work")
HERE=Path(__file__).resolve().parent
TRAINER=HERE/"sx01_train_cxr.py"
sys.path.insert(0,str(HERE))
from codex_speed_helpers import make_fast_ap_class,search_best_global_gate_sorted
def cls_dump(path,name):
    tree=ast.parse(path.read_text())
    return ast.dump(next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==name),include_attributes=False)
approved=ROOT/"codex_assist_20261202/sx01_train_cxr.pre_speed.py"
assert cls_dump(TRAINER,"DetachedSmoothAPQueue")==cls_dump(approved,"DetachedSmoothAPQueue"),"AP implementation changed; rerun equivalence verification first"
spec=importlib.util.spec_from_file_location("sx01_gemini_trainer",TRAINER)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
assert m.RARE_AP_WEIGHTS==[1.55,1.75,1.55,1.35,1.10,1.00,1.00,1.00,1.00]
m.DetachedSmoothAPQueue=make_fast_ap_class(m.DetachedSmoothAPQueue,m.RARE_AP_WEIGHTS)
m.search_best_global_gate=search_best_global_gate_sorted
print("[CODEX AP SPEED] Tested dense AP/Gate enabled; Gemini EMA left intact. trainer_sha256="+hashlib.sha256(TRAINER.read_bytes()).hexdigest(),flush=True)
if __name__=="__main__":
    m.main()

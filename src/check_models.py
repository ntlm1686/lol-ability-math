"""Validate models/*.json against the source data.
Usage: python check_models.py <raw_dir> <models_dir> [Champion ...]     (no names = all model files)"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from model_lib import load, validate
RAW, MODELS = Path(sys.argv[1]), Path(sys.argv[2])
only = sys.argv[3:]
MER = {v["key"]: v for v in json.load(open(RAW / "meraki_champions.json", encoding="utf-8")).values()}
DD = json.load(open(RAW / "ddragon_en.json", encoding="utf-8"))["data"]
ok, summary = True, {}
files = [MODELS / f"{c}.json" for c in only] if only else sorted(MODELS.glob("*.json"))
for f in files:
    if not f.exists():
        print(f"{f.stem}: 文件不存在"); ok = False; continue
    try:
        m = load(f)
        errors, r = validate(m, MER.get(m["champion"]), DD.get(m["champion"]))
        if m["champion"] != f.stem: errors.append("champion field does not match file name")
    except Exception as x:
        print(f"{f.stem}: 无法读取或校验: {type(x).__name__}: {x}"); ok = False; continue
    ok &= not errors and not r["numbers_missing"]
    summary[f.stem] = {**{k: v for k, v in r.items() if k not in ("numbers_missing", "warnings")},
                       "missing": len(r["numbers_missing"]), "warnings": len(r["warnings"]), "errors": len(errors)}
    print(f"{m['champion']}: {r['abilities']} 技能, {r['effects']} 效果 (special/custom {r['special']}), "
          f"数值 {r['numbers_matched']} 对上 + {r['numbers_derived']} 推导 / 共 {r['numbers']}, 缺 {len(r['numbers_missing'])}, 假设 {r['assumptions']} 条, 错误 {len(errors)}")
    for e in errors: print("   错误:", e)
    for e in r["numbers_missing"]: print("   资料里有、模型里没有:", e)
    for e in r["warnings"]: print("   提醒:", e)
if not only:
    json.dump(summary, open(MODELS.parent / "out" / "model_check.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
sys.exit(0 if ok else 1)

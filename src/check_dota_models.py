"""Validate Dota 2 ability models (models_dota/<hero>.json) against the Dota data.
Usage: python src/check_dota_models.py [hero ...]        (no names = every model file; also writes out/dota_model_check.json)

Same structure rules as League models (model_lib.validate), plus:
  - the ability keys must be exactly the ones dota_source.slots() gives
  - every non-zero number in the data (except Scepter/Shard/tooltip/facet numbers) must be in the model: a number that
    changes with rank as a list literal of the same length (or the same list divided by 100), a single number anywhere
    in the ability, or the attribute key listed in `derived` with a Chinese explanation
  - cooldown and mana cost must equal the data (reported as 提醒 when they differ)
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import model_lib as ml
import dota_source as ds

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models_dota"


def all_numbers(obj, lists, singles):
    """collect list literals and single numbers from every value of an ability (numbers, lists, expression strings)"""
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        singles.add(round(float(obj), 6))
    elif isinstance(obj, str):
        try:
            _, l, k = ml.names_and_numbers(obj)
            lists.extend(l)
            singles.update(round(float(x), 6) for x in k)
        except SyntaxError:
            singles.update(round(float(x), 6) for x in re.findall(r"-?\d+(?:\.\d+)?", obj))
    elif isinstance(obj, list):
        if obj and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in obj):
            lists.append(obj)
        for x in obj:
            all_numbers(x, lists, singles)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k not in ("assumptions", "derived", "inputs", "desc", "name", "max_rank"):
                all_numbers(v, lists, singles)


TIMED = re.compile(r"duration(?!_mult)|delay|interval|(?<!over)_time$|^time_|tick|lifetime|fade", re.I)


def time_numbers(ab, states):
    """single numbers written where a duration belongs: duration / t / every / state amounts and durations, cast time,
    charge recharge (a 'Duration' number found only as a distance or a damage does not count)"""
    out = set()
    for e, field in ml.expressions(ab, states):
        if field in ml.TIME_FIELDS:
            _, l, k = (set(), [], [])
            try:
                _, l, k = ml.names_and_numbers(e)
            except SyntaxError:
                k = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", str(e))]
            out.update(round(float(x), 6) for x in k)
            out.update(round(float(x), 6) for lst in l for x in lst)
    for ev, ef in ml.iter_effects(ab):  # a buff to a duration ("illusions last 2 seconds longer"), an effect's own delay
        if ef.get("t") is not None:
            tmp_l, tmp_s = [], set()
            all_numbers(ef.get("t"), tmp_l, tmp_s)
            out |= tmp_s | {round(float(x), 6) for lst in tmp_l for x in lst}
        if ef.get("type") == "buff" and "duration" in str(ef.get("stat", "")):
            tmp_l, tmp_s = [], set()
            all_numbers(ef.get("amount"), tmp_l, tmp_s)
            out |= tmp_s | {round(float(x), 6) for lst in tmp_l for x in lst}
    c = ab.get("cast", {})
    for v in (c.get("cast_time"), (c.get("charges") or {}).get("recharge"), c.get("channel")):
        tmp_l, tmp_s = [], set()
        all_numbers(v, tmp_l, tmp_s)
        out |= tmp_s | {round(float(x), 6) for lst in tmp_l for x in lst}
    return out


def same(a, b):
    return len(a) == len(b) and all(abs(float(x) - float(y)) < 1e-6 for x, y in zip(a, b))


def check(hero):
    f = MODELS / f"{hero}.json"
    m = ml.load(f)
    errors, r = ml.validate(m)
    errors = [e for e in errors if not re.match(r"missing ability [PQWER]$", e)]
    if m.get("hero") != hero:
        errors.append("hero field does not match file name")
    want = ds.slots(hero)
    keys = [k for k, _, _ in want]
    if sorted(m["abilities"]) != sorted(keys):
        errors.append(f"ability keys {sorted(m['abilities'])} != data {sorted(keys)}")
    missing, warnings, n_num, n_match, n_der = [], list(r["warnings"]), 0, 0, 0
    for key, ids, row in want:
        ab = m["abilities"].get(key)
        if ab is None:
            continue
        if ab.get("name") != row["name"]:
            warnings.append(f"{key}: name {ab.get('name')!r} != data {row['name']!r}")
        lists, singles = [], set()
        all_numbers(ab, lists, singles)
        all_numbers(m.get("state", {}), lists, singles)
        derived = ab.get("derived", {})
        timed = time_numbers(ab, m.get("state", {}))
        L, S, cd, mc = ds.numbers(ids)
        for k, hd, v in L:
            n_num += 1
            if any(same(v, l) or same([x / 100 for x in v], l) or same([-x for x in v], l) or same([-x / 100 for x in v], l) for l in lists):
                n_match += 1
            elif k in derived:
                n_der += 1
            else:
                missing.append(f"{key} {k} = {'/'.join(f'{x:g}' for x in v)}")
        for k, hd, v in S:
            n_num += 1
            pool = timed if TIMED.search(k) and not re.search(r"attack|per_interval|pct", k) else singles
            if any(round(c, 6) in pool for c in (v, v / 100, -v, -v / 100)):
                n_match += 1
            elif k in derived:
                n_der += 1
            else:
                missing.append(f"{key} {k} = {v:g}")
        c = ab.get("cast", {})
        for what, want_v, expr in (("cooldown", cd, c.get("cooldown")), ("mana", mc, (c.get("cost") or {}).get("amount"))):
            if not want_v:
                continue
            got = []
            if expr is not None:
                try:
                    _, l, k = ml.names_and_numbers(expr)
                    got = l[0] if l else (k[:1] * len(want_v) if len(k) == 1 else [])
                except SyntaxError:
                    pass
            if not (same(got, want_v) or (len(set(want_v)) == 1 and got and len(set(got)) == 1 and abs(got[0] - want_v[0]) < 1e-6)):
                warnings.append(f"{key}: {what} {expr} differs from data {want_v}")
    rep = {"abilities": r["abilities"], "effects": r["effects"], "special": r["special"], "assumptions": r["assumptions"],
           "numbers": n_num, "numbers_matched": n_match, "numbers_derived": n_der, "missing": len(missing),
           "warnings": len(warnings), "errors": len(errors)}
    return errors, missing, warnings, rep


def main():
    heroes = sys.argv[1:] or sorted(p.stem for p in MODELS.glob("*.json"))
    ok, summary = True, {}
    for h in heroes:
        if not (MODELS / f"{h}.json").exists():
            print(f"{h}: 文件不存在"); ok = False; continue
        try:
            errors, missing, warnings, rep = check(h)
        except Exception as x:
            print(f"{h}: 无法读取或校验: {type(x).__name__}: {x}"); ok = False; continue
        summary[h] = rep
        ok &= not errors and not missing
        print(f"{h}: {rep['abilities']} 技能, {rep['effects']} 效果 (special/custom {rep['special']}), 数值 {rep['numbers_matched']} 对上 + "
              f"{rep['numbers_derived']} 推导 / 共 {rep['numbers']}, 缺 {len(missing)}, 假设 {rep['assumptions']} 条, 错误 {len(errors)}")
        for e in errors: print("   错误:", e)
        for e in missing: print("   资料里有、模型里没有:", e)
        for e in warnings: print("   提醒:", e)
    if not sys.argv[1:]:
        json.dump(summary, open(ROOT / "out" / "dota_model_check.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

"""Trim out/*.json into the two data files the report page fetches. Usage: python make_site.py <out_dir> <site_dir>"""
import json, sys
from pathlib import Path
OUT, SITE = Path(sys.argv[1]), Path(sys.argv[2])
D = json.load(open(OUT / "abilities.json", encoding="utf-8"))
keep = ["champion", "champion_zh", "title_zh", "slot", "name_zh", "range", "attack_range", "category", "targeting", "damage_type", "tags",
        "cd", "dmg_formula", "dmg_ref_max", "labelled"]
with open(SITE / "abilities.json", "w", encoding="utf-8") as f:
    f.write("[\n" + ",\n".join(json.dumps({k: r[k] for k in keep}, ensure_ascii=False, separators=(",", ":"))
                               for r in D["abilities"]) + "\n]\n")
S = json.load(open(OUT / "stats.json", encoding="utf-8"))
S.pop("dmg_points"); [v.pop("rank1") for v in S["cd"].values()]
S["patch"], S["ref_stats"] = D["patch"], D["ref_stats"]
json.dump(S, open(SITE / "stats.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
sim = OUT / "similar_site.json"  # written by similarity.py
if sim.exists():
    (SITE / "similar.json").write_bytes(sim.read_bytes())
# ability models: one file with every champion's model, plus checker results
models = {}
for f in sorted((OUT.parent / "models").glob("*.json")):
    m = json.load(open(f, encoding="utf-8"))
    models[m["champion"]] = m
check = json.load(open(OUT / "model_check.json", encoding="utf-8"))

# numbers for the charts: every formula evaluated at the reference stats, per ability rank
sys.path.insert(0, str(Path(__file__).parent))
from model_lib import evaluate
R = D["ref_stats"]
REF = dict(AD=R["AD"], bAD=R["bAD"], AP=R["AP"], HP=2500, bHP=1000, cur_hp=2500, missing_hp=0, hp_pct=1, armor=90, b_armor=50,
           MR=60, b_MR=20, mana=1000, max_mana=1000, b_mana=500, AS=1.0, b_AS=0.4, MS=380, b_MS=45, crit=0, lethality=0,
           ability_haste=0, level=13, armor_pen_pct=0, t_max_hp=R["tMaxHP"], t_cur_hp=R["tMaxHP"], t_missing_hp=0, t_hp_pct=1,
           t_bHP=1000, t_armor=80, t_MR=50, t_AP=100, t_AD=150, t_MS=345, dmg=100)


def num(expr, ctx):
    if expr is None or isinstance(expr, bool):
        return None
    try:
        v = float(evaluate(expr, ctx))
        return round(v, 2) if v == v and abs(v) < 1e7 else None
    except Exception:
        return None


def viz(m):
    out, states = {}, m.get("state", {})
    for key, ab in m["abilities"].items():
        n = ab.get("max_rank") or 1
        base = {**REF, **{k: 0 for k in states}, **{k: 1 for k in ab.get("inputs", {})}}
        at = lambda r: {**base, "rank": r}
        cast = ab.get("cast", {})
        cd = [num(cast.get("cooldown"), at(r)) for r in range(1, n + 1)]
        series, tl, seen = [], [], set()
        for ev in ab.get("events", []):
            timed = ev.get("when") in ("cast", "after", "hit")
            t = num(ev.get("t"), at(n)) or 0
            if ev.get("when") == "hit" and not t:
                t = num(cast.get("cast_time"), at(n)) or 0
            for ef in ev.get("do", []):
                ty = ef.get("type")
                if ty in ("damage", "heal", "shield"):
                    vals = [num(ef.get("amount"), at(r)) for r in range(1, n + 1)]
                    sig = (ty, ef.get("dtype"), tuple(vals))
                    if all(v is not None for v in vals) and max(vals) > 0 and sig not in seen:
                        seen.add(sig)
                        series.append({"type": ty, "dtype": ef.get("dtype"), "when": ev.get("when"), "vals": vals,
                                       "to": ef.get("to") if isinstance(ef.get("to"), str) and len(ef["to"]) < 24 else None,
                                       "cond": bool(ev.get("if"))})
                if timed:
                    dur = num(ef.get("duration"), at(n)) or 0
                    name = ef.get("kind") or ef.get("stat") or ef.get("name") or ef.get("entity")
                    if ty == "state":
                        if ef.get("op") not in ("set", "add") or ef.get("name") not in states:
                            continue
                        dur = num(states[ef["name"]].get("duration"), at(n)) or 0
                    tl.append({"t": t, "type": ty, "name": name, "dtype": ef.get("dtype"), "dur": dur})
        series.sort(key=lambda s: -max(s["vals"]))
        out[key] = {"cd": cd if all(v is not None for v in cd) and any(cd) else None, "series": series[:4], "tl": tl[:12],
                    "cast_time": num(cast.get("cast_time"), at(n)) or 0}
    return out


json.dump({"models": models, "check": check, "viz": {c: viz(m) for c, m in models.items()}}, open(SITE / "models.json", "w", encoding="utf-8"),
          ensure_ascii=False, separators=(",", ":"))
for extra in ("combo.json", "newchamp.json", "designkit.json", "dota.json", "cross.json"):
    if (OUT / extra).exists():
        (SITE / extra).write_bytes((OUT / extra).read_bytes())
if (OUT / "compare.json").exists():
    (SITE / "compare.json").write_bytes((OUT / "compare.json").read_bytes())
msim = OUT / "model_similarity.json"  # written by model_similarity.py
if msim.exists():
    (SITE / "model_similarity.json").write_bytes(msim.read_bytes())

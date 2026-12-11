"""Dota 2 combos through the same simulator as League's (combo.py): each hero's usual full combo and its signature small
combos, from data/combos_dota.json (hand-written, like data/combos.json). Writes out/combo_dota.json.

    python src/combo_dota.py models_dota out            # all heroes
    python src/combo_dota.py models_dota out pudge axe  # print these heroes' results, write nothing
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import combo
from model_lib import load

# a level-15 hero with some items, against a hero with 2500 health and mana (League: level 13, 3000 health)
STATS = dict(combo.STATS, AD=150, bAD=60, STR=60, AGI=50, INT=40, b_STR=20, b_AGI=15, b_INT=10, primary=60, spell_amp=0.1,
             HP=2200, bHP=600, cur_hp=2200, armor=12, MR=0.25, AS=1.3, MS=330, mana=1000, max_mana=1000)
# The simulator reduces damage as League does, 100 / (100 + armor); a Dota hero with 10 armor and 25% magic resistance takes
# 63% of physical and 75% of magic damage, which League's formula gives at armor 59 and MR 33.
TARGET = dict(max_hp=2500, armor=59, MR=33, t_mana=800, t_max_mana=1200, t_STR=60, t_INT=40)


def ranks(model):
    """basic abilities at their top level (4), the ultimate at its second of three, like a hero around level 15"""
    r = {}
    for k, ab in model["abilities"].items():
        top = ab.get("max_rank") or 1
        r[k] = min(2, top) if k[0] == "R" else top
    return r


def run_hero(m, full, minis):
    combo.STATS, combo.TARGET, combo.RANKS = STATS, TARGET, ranks(m)
    p = combo.profile(m, None, full)
    if p is None:
        return None
    units = []
    for seq, mini in [([k], False) for k in m["abilities"] if k[0] in "QWERDFGH" and len(k) == 1 or k[0] == "X"] + [(q, True) for q in minis]:
        if not all(a == "A" or a in m["abilities"] for a in seq):
            continue
        try:
            u = combo.profile(m, None, list(seq), only=set(seq))
        except Exception:
            u = None
        if u and u["source"] == "known":
            units.append({"seq": list(seq), "mini": mini, "v": u["v"]})
    p["units"] = units
    return p


def main():
    MODELS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
    only = sys.argv[3:]
    FULL, MINI = {}, {}
    for f in [MODELS.parent / "data" / "combos_dota.json"] + sorted((MODELS.parent / "data" / "combos_dota_parts").glob("*.json")):
        if f.exists():
            d = json.load(open(f, encoding="utf-8"))
            FULL.update(d.get("combos", {}))
            MINI.update(d.get("mini", {}))
    out, failed, unknown = {}, [], []
    for f in sorted(MODELS.glob("*.json")):
        h = f.stem
        if only and h not in only:
            continue
        m = load(f)
        full = FULL.get(h)
        if full and not all(a == "A" or a in m["abilities"] for a in full):
            unknown.append(h)
        p = run_hero(m, full, MINI.get(h, []))
        if p is None:
            failed.append(h)
            continue
        out[h] = p
        if only:
            print(h, "".join(p["order"]), p["source"], p["v"])
            for u in p["units"]:
                if u["mini"]:
                    print("   mini", "-".join(u["seq"]), {k: u["v"][k] for k in combo.UNIT_DIMS})
    if only:
        return
    json.dump({"unit_dims": combo.UNIT_DIMS, "dims": combo.DIMS, "dims_zh": combo.DIMS_ZH, "window": combo.WINDOW, "target": TARGET,
               "heroes": out}, open(OUT / "combo_dota.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(out)} 个英雄跑出了连招（{sum(p['source'] == 'known' for p in out.values())} 个用整理好的连招）；失败 {failed}；连招里有模型没有的键 {unknown}")


if __name__ == "__main__":
    main()

"""Dota 2 source material for the hand-written ability models (models_dota/<hero>.json).

    python src/dota_source.py pudge magnataur      # print what a model has to cover

Each hero's abilities are the same cleaned list dota.py uses (sub-buttons dropped, same-name buttons merged), keyed:
R = ultimate (R2 if a hero has two), P = innate passive (P2...), and the rest Q W E D F G in the game's order.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "dota"
# numbers that only matter with an upgrade item, or that only repeat another number for the tooltip
SKIP_KEY = re.compile(r"scepter|shard|tooltip|facet|^max_level$", re.I)


def _beh(a):
    b = a.get("behavior") or []
    return b if isinstance(b, list) else [b]


def _vals(v):
    vs = v if isinstance(v, list) else [v]
    out = []
    for x in vs:
        try:
            out.append(float(str(x).strip().rstrip("%")))
        except ValueError:
            return None
    return out


_CACHE = {}


def _rows():
    if "rows" not in _CACHE:
        import dota
        _CACHE["rows"] = dota.dota_rows()[0]
    return _CACHE["rows"]


def load():
    if "load" in _CACHE:
        return _CACHE["load"]
    H = json.load(open(RAW / "heroes.json", encoding="utf-8"))
    A = json.load(open(RAW / "abilities.json", encoding="utf-8"))
    _CACHE["load"] = ({h["name"][len("npc_dota_hero_"):]: h for h in H.values()}, A)
    return _CACHE["load"]


def slots(hero):
    """-> list of (key, [ability ids], merged ability dict). Uses dota.dota_rows' choice of abilities and ultimates."""
    import dota, itertools
    rows = [r for r in _rows() if r["hero"] == hero]
    _, A = load()
    HA = json.load(open(RAW / "hero_abilities.json", encoding="utf-8"))["npc_dota_hero_" + hero]["abilities"]
    out, basics, ult_n, inn_n = [], itertools.chain("QWEDFGH", (f"X{i}" for i in itertools.count(1))), 0, 0
    for r in rows:
        ids = [n for n in HA if n == r["id"] or (A.get(n, {}).get("dname") and re.sub(r"\s*\(.*\)$", "", A[n]["dname"]) == r["name"]
                                                 and n not in dota.SUB_BUTTONS)]
        ids = list(dict.fromkeys([r["id"]] + ids))
        a = A[r["id"]]
        if r["ult"]:
            ult_n += 1
            key = "R" if ult_n == 1 else f"R{ult_n}"
        elif r["passive"] and "Hidden" in _beh(a):
            inn_n += 1
            key = "P" if inn_n == 1 else f"P{inn_n}"
        else:
            key = next(basics)
        out.append((key, ids, r))
    return out


def numbers(ids):
    """-> (list numbers [(key, header, values)], single numbers [(key, header, value)], cd, mc) a model must contain"""
    _, A = load()
    lists, singles, seen = [], [], set()
    cd = mc = None
    for n in ids:
        a = A[n]
        cd = cd or _vals(a.get("cd")) if a.get("cd") not in (None, "", "0") else cd
        mc = mc or _vals(a.get("mc")) if a.get("mc") not in (None, "", "0") else mc
        for x in a.get("attrib", []):
            k = x["key"]
            if SKIP_KEY.search(k) or k in seen:
                continue
            v = _vals(x.get("value"))
            if not v or all(abs(y) < 1e-9 for y in v):
                continue
            seen.add(k)
            if len(set(v)) > 1:
                lists.append((k, x.get("header", ""), v))
            else:
                singles.append((k, x.get("header", ""), v[0]))
    return lists, singles, cd, mc


def dump(hero):
    H, A = load()
    h = H[hero]
    print(f"### {hero}  {h['localized_name']}  attack={h['attack_type']} range={h['attack_range']} primary={h['primary_attr']} "
          f"str={h['base_str']}+{h['str_gain']} agi={h['base_agi']}+{h['agi_gain']} int={h['base_int']}+{h['int_gain']} "
          f"ms={h['move_speed']} armor={h['base_armor']} roles={h.get('roles')}")
    for key, ids, r in slots(hero):
        a = A[ids[0]]
        lists, singles, cd, mc = numbers(ids)
        print(f"## {key} {r['name']}  ids={ids}  behavior={_beh(a)} dmg_type={a.get('dmg_type')} target_team={a.get('target_team')} "
              f"target_type={a.get('target_type')} bkbpierce={a.get('bkbpierce')} dispellable={a.get('dispellable')}")
        for n in ids:
            if A[n].get("desc"):
                print("   desc:", re.sub(r"\s+", " ", A[n]["desc"]))
        if not any(A[n].get("desc") for n in ids):
            print("   desc: (none in the data) lore:", A[ids[0]].get("lore"))
        print(f"   cd={cd} mc={mc}")
        for k, hd, v in lists:
            print(f"   * {k} ({hd.strip(': ')}) = {'/'.join(f'{x:g}' for x in v)}")
        for k, hd, v in singles:
            print(f"   * {k} ({hd.strip(': ')}) = {v:g}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    for hero in sys.argv[1:]:
        dump(hero)

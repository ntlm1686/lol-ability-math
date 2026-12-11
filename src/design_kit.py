"""Assemble a complete, runnable kit for a champion that does not exist yet.

Usage: python design_kit.py <models_dir> <out_dir>      (run after newchamp.py; writes out/designkit.json)

Given a design brief (primary class, melee or ranged) and the capabilities the kit should and should not have,
pick five existing abilities, one per key and from five different champions, that together deliver exactly
those capabilities, and put them together as one model in the same format as models/*.json. The result is a
first draft made of precedents ("a Q like Amumu's, an ultimate like Malphite's"), not an invention: every number
and shape in it is one that already shipped.

The page runs the same search in JavaScript (assemble() below is written so that both give the same kit).

Checked here, on the kits that came out from 2019 on, building only from abilities that existed before:
  runs          the assembled model passes the validator and the simulator plays a combo with it
  capabilities  how many of the 22 capabilities come out as asked
  resemblance   how like the real champion the draft is, on the fine-grained ability features the search never saw,
                next to the closest earlier champion, a random earlier champion of the same class, and the best
                earlier champion there is (an upper bound nobody could know in advance)
"""
import copy
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import model_lib as ml
import model_similarity as ms
import newchamp as nc

MODELS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
STATS = dict(AD=200, bAD=120, AP=100, HP=2500, bHP=800, level=13, armor=80, MR=50, AS=1.0, MS=345, mana=1000,
             max_mana=1000, cur_hp=2500, missing_hp=0, hp_pct=1)
CAPS = nc.CAPS
SLOTS = "PQWER"
W_UNWANTED, W_CLASS, W_REACH, W_COUPLED = 1.5, 0.4, 0.4, 0.7


def build_pool(D, year):
    """one entry per main-form ability: which capabilities it delivers, whose it is, and how tied it is to the rest of its kit"""
    DD = D["DD"]
    pool = []
    for f in sorted(MODELS.glob("*.json")):
        m = json.load(open(f, encoding="utf-8"))
        c = m["champion"]
        text = {k: json.dumps({a: b for a, b in ab.items() if a not in ("assumptions", "derived", "name")}, ensure_ascii=False)
                for k, ab in m["abilities"].items()}
        for r in D["rows"]:
            if r["champion"] != c or len(r["key"]) != 1:
                continue
            refs = [n for n in m.get("state", {}) if re.search(rf"\b{re.escape(n)}\b", text[r["key"]])]
            coupled = sum(any(re.search(rf"\b{re.escape(n)}\b", t) for k, t in text.items() if k != r["key"]) for n in refs)
            pool.append({"c": c, "s": r["key"], "caps": [j for j, pat in enumerate(CAPS.values()) if any(re.search(pat, a) for a in r["atoms"])],
                         "cls": DD[c]["tags"][0], "melee": int(DD[c]["stats"]["attackrange"] < 300), "coupled": coupled,
                         "refs": refs, "year": year[c], "atoms": r["atoms"]})
    return pool


def assemble(pool, want, cls, melee, ban=()):
    """want: list of 0/1 per capability. -> five pool entries (P Q W E R), from five different champions.
    Deterministic: fill R, Q, W, E, P in that order with the best addition, then keep replacing single abilities
    while that improves the score. Ties go to the earlier pool entry."""
    n = len(want)
    fits = {s: [i for i, a in enumerate(pool) if a["c"] not in ban and (a["s"] == s if s in "PR" else a["s"] in "QWE")] for s in SLOTS}
    own = [W_CLASS * (a["cls"] == cls) + W_REACH * (a["melee"] == melee) - W_COUPLED * a["coupled"] for a in pool]

    def score(pick):
        got = [0] * n
        for i in pick:
            for j in pool[i]["caps"]:
                got[j] += 1
        v = sum(own[i] for i in pick)
        for j in range(n):
            if want[j]:
                v += 1.0 if got[j] else 0.0
            else:
                v -= W_UNWANTED * got[j]
        return v

    pick = {}
    for s in "RQWEP":
        best, bv = None, -1e9
        for i in fits[s]:
            if any(pool[i]["c"] == pool[k]["c"] for k in pick.values()):
                continue
            v = score(list(pick.values()) + [i])
            if v > bv + 1e-9:
                best, bv = i, v
        pick[s] = best
    for _ in range(6):
        changed = False
        for s in "RQWEP":
            cur = score(list(pick.values()))
            best, bv = pick[s], cur
            others = [k for t, k in pick.items() if t != s]
            for i in fits[s]:
                if i == pick[s] or any(pool[i]["c"] == pool[k]["c"] for k in others):
                    continue
                v = score(others + [i])
                if v > bv + 1e-9:
                    best, bv = i, v
            if best != pick[s]:
                pick[s], changed = best, True
        if not changed:
            break
    return {s: pool[pick[s]] for s in SLOTS}


def to_model(kit, name="Draft"):
    """the five donors' abilities as one model, with the internal states they use"""
    model = {"champion": name, "state": {}, "abilities": {}}
    for s in SLOTS:
        a = kit[s]
        src = json.load(open(MODELS / f"{a['c']}.json", encoding="utf-8"))
        ab = copy.deepcopy(src["abilities"][a["s"]])
        ab["assumptions"] = [f"模板：{a['c']} 的 {a['s']}"] + list(ab.get("assumptions", []))
        if s == "P":
            ab["kind"] = ab.get("kind", "passive")
        model["abilities"][s] = ab
        for n_ in a["refs"]:
            model["state"].setdefault(n_, src["state"][n_])
    return model


def check(model):
    """-> (validator errors, simulator error or None, damage of a Q W E R combo with attacks)"""
    errors, _ = ml.validate(model)
    try:
        sim = ml.Sim(model, dict(STATS), dict(max_hp=3000, armor=80, MR=50), dict(P=1, Q=5, W=3, E=3, R=2))
        sim.run([(0, "Q"), (0.5, "W"), (1, "E"), (1.5, "AA"), (2, "R"), (3, "AA")], until=15)
        return errors, None
    except Exception as x:
        return errors, f"{type(x).__name__}: {x}"


def kit_atoms(model):
    """player-visible features of a whole kit, recomputed for the keys the abilities now sit on"""
    out = set()
    for k, ab in model["abilities"].items():
        A, _ = ms.atoms_and_numbers(k, ab, model.get("state", {}), True, 0, None)
        out |= {a for a in A if ms.zh_atom(a)}
    return out


def main():
    D, year, rel, zh = nc.load()
    DD = D["DD"]
    pool = build_pool(D, year)
    names = list(CAPS)
    Y = {c: [int(any(j in a["caps"] for a in pool if a["c"] == c)) for j in range(len(names))] for c in D["champs"]}
    real = {c: {a for r in D["rows"] if r["champion"] == c and len(r["key"]) == 1 for a in r["atoms"] if ms.zh_atom(a)} for c in D["champs"]}
    df = {}
    for v in real.values():
        for a in v:
            df[a] = df.get(a, 0) + 1
    idf = lambda a: np.log(len(real) / (1 + df.get(a, 0))) + 1

    def sim(A, B):
        num = sum(idf(a) ** 2 for a in A & B)
        return float(num / (np.sqrt(sum(idf(a) ** 2 for a in A)) * np.sqrt(sum(idf(a) ** 2 for a in B)) + 1e-9))

    rng = np.random.default_rng(0)
    res, rows = {}, []
    for split in (2016, 2019, 2022):
        old = [a for a in pool if a["year"] < split]
        oldc = sorted({a["c"] for a in old})
        t = {"n": 0, "valid": 0, "runs": 0, "caps": [], "caps_nearest": [], "draft": [], "nearest": [], "random": [], "oracle": []}
        for c in D["champs"]:
            if year[c] < split:
                continue
            cls, melee = DD[c]["tags"][0], int(DD[c]["stats"]["attackrange"] < 300)
            kit = assemble(old, Y[c], cls, melee)
            model = to_model(kit)
            errors, crash = check(model)
            got = [int(any(j in kit[s]["caps"] for s in SLOTS)) for j in range(len(names))]
            GA = kit_atoms(model)
            agree = lambda d: sum(a == b for a, b in zip(Y[d], Y[c])) + 0.5 * (DD[d]["tags"][0] == cls) + 0.5 * (int(DD[d]["stats"]["attackrange"] < 300) == melee)
            near = max(oldc, key=agree)
            same = [d for d in oldc if DD[d]["tags"][0] == cls]
            t["n"] += 1
            t["valid"] += not errors
            t["runs"] += crash is None
            t["caps"].append(np.mean([a == b for a, b in zip(got, Y[c])]))
            t["caps_nearest"].append(np.mean([a == b for a, b in zip(Y[near], Y[c])]))
            t["draft"].append(sim(GA, real[c]))
            t["nearest"].append(sim(real[near], real[c]))
            t["random"].append(float(np.mean([sim(real[d], real[c]) for d in rng.choice(same, min(10, len(same)), replace=False)])))
            t["oracle"].append(max(sim(real[d], real[c]) for d in oldc))
            if split == 2019:
                rows.append({"champion": c, "year": year[c], "kit": {s: [kit[s]["c"], kit[s]["s"]] for s in SLOTS}, "caps": round(float(t["caps"][-1]), 2),
                             "draft": round(t["draft"][-1], 2), "nearest": [near, round(t["nearest"][-1], 2)], "errors": errors[:2], "crash": crash})
        res[str(split)] = {k: (round(float(np.mean(v)), 3) if isinstance(v, list) else v) for k, v in t.items()}
        res[str(split)]["beats_nearest"] = round(float(np.mean(np.array(t["draft"]) > np.array(t["nearest"]))), 3)
        print(split, res[str(split)])
    for r in rows[:8]:
        print(" ", zh[r["champion"]], r["year"], {s: zh[k[0]] + k[1] for s, k in r["kit"].items()}, "能力一致", r["caps"], "像本尊", r["draft"], "最近先例", zh[r["nearest"][0]], r["nearest"][1], r["errors"], r["crash"])
    AB = {(r["champion"], r["slot"]): r for r in D["AB"]}
    out = {"caps": names, "weights": {"unwanted": W_UNWANTED, "cls": W_CLASS, "reach": W_REACH, "coupled": W_COUPLED}, "tests": res, "examples": rows,
           "pool": [{"c": a["c"], "s": a["s"], "caps": a["caps"], "cls": a["cls"], "melee": a["melee"], "coupled": a["coupled"],
                     "name": (AB.get((a["c"], a["s"])) or {}).get("name_zh") or a["s"]} for a in pool]}
    json.dump(out, open(OUT / "designkit.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    main()

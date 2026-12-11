"""What a champion's full combo does, measured by running it through the simulator.

Usage: python combo.py <models_dir> <out_dir>        (writes out/combo.json)

Two kits can do the same job with the pieces in different slots: Malphite dashes in and knocks everyone up with
one button, Amumu needs two. Comparing ability against ability misses that; comparing what the whole combo
does to the fight does not. For every champion this runs the combo players actually use (data/combos.json, kept by hand), or where none is listed searches
all 24 orders of Q W E R for the one that deals most damage in 6 seconds, one action every 0.5 s against one dummy,
and records what that combo amounts to: damage and when it lands, its type, how much of it is area damage, seconds of hard and
soft control, dashes, displacement, healing and shielding, and how far away the combo can start.
Everything that is cast is assumed to hit; numbers are at fixed reference stats, so they compare kits, not builds.
"""
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from model_lib import PRIMARY, Sim, evaluate, load, names_and_numbers
from model_similarity import HARD, reach, scope, side

STATS = dict(AD=200, bAD=120, AP=100, HP=2500, bHP=800, level=13, armor=80, MR=50, AS=1.0, MS=345, mana=1000,
             max_mana=1000, cur_hp=2500, missing_hp=0, hp_pct=1)
TARGET = dict(max_hp=3000, armor=80, MR=50)
RANKS = dict(P=1, Q=5, W=3, E=3, R=2)
STEP, WINDOW = 0.5, 6.0
DIMS = ["dmg3", "dmg6", "magic", "physical", "true", "area_dmg", "from_attacks", "hard_cc", "hard_cc_area", "soft_cc", "dashes", "displace",
        "sustain", "ally", "immune", "reach", "half_time", "self_buffs", "stealth"]
DIMS_ZH = {"dmg3": "3 秒内伤害", "dmg6": "6 秒内伤害", "magic": "魔法伤害占比", "physical": "物理伤害占比", "true": "真实伤害占比",
           "area_dmg": "范围伤害占比", "from_attacks": "普攻伤害占比", "hard_cc": "硬控秒数", "hard_cc_area": "范围硬控秒数",
           "soft_cc": "软控秒数", "dashes": "自身位移次数", "displace": "强制位移次数", "sustain": "回复 + 护盾", "ally": "帮队友的效果数",
           "immune": "免疫 / 减伤次数", "reach": "起手距离", "half_time": "打出一半伤害用时",
           "self_buffs": "给自己的增益种类", "stealth": "有隐身"}


class Rec(Sim):
    """a Sim that also keeps what happened as data"""

    def __init__(self, *a, **k):
        self.rec = []
        super().__init__(*a, **k)

    def damage(self, slot, pre, dtype, label, proc=True):
        area = getattr(self, "_area", False)  # read now: an on-damage passive fired below runs apply() again
        i = len(self.rec)
        self.rec.append(None)
        super().damage(slot, pre, dtype, label, proc)
        post = pre * 100 / (100 + self.t["armor"] * (1 - self.s["armor_pen_pct"])) if dtype == "physical" else \
            pre * 100 / (100 + self.t["MR"]) if dtype == "magic" else pre
        self.rec[i] = ("dmg", self.now, post, dtype, slot, area)

    def act(self, action):
        """a key whose plain form does nothing right now (Karma's Q while Mantra is up, Hwei's Q on its own) casts its second form"""
        n = len(self.rec)
        super().act(action)
        if len(self.rec) == n and action + "2" in self.m["abilities"]:
            super().act(action + "2")

    def apply(self, slot, ef, extra):
        t = ef["type"]
        self._area = t == "damage" and scope(ef.get("to")) == "area"
        try:
            if t == "cc":
                # a control whose length the source does not give (Sett's suppression lasts as long as the carry) counts as one second
                self.rec.append(("cc", self.now, min(self.num(ef.get("duration"), slot, extra), 4) if ef.get("duration") is not None else 1.0, ef.get("kind"), scope(ef.get("to")), side(ef.get("to"))))
            elif t == "move":
                self.rec.append(("move", self.now, ef.get("kind"), side(ef.get("who") or ef.get("to") or "self")))
            elif t in ("heal", "shield"):
                sd = side(ef.get("to"))
                try:
                    amt = float(evaluate(ef["amount"], self.ctx(slot, extra)))
                except Exception:
                    amt = 0
                self.rec.append((t, self.now, amt, "self" if sd == "self" else "ally"))
            elif t == "status":
                self.rec.append(("status", self.now, ef.get("kind"), side(ef.get("to"))))
            elif t == "buff" and side(ef.get("to")) == "ally":
                self.rec.append(("allybuff", self.now))
            elif t == "buff" and side(ef.get("to")) == "self" and not str(ef.get("amount", "")).lstrip().startswith("-"):
                self.rec.append(("selfbuff", self.now, ef.get("stat")))
        except Exception:
            pass
        super().apply(slot, ef, extra)
        self._area = False


def run(model, order, known=False, inputs=None, recast=False):
    """order: for a known combo the exact action list (A = attack); for a searched one the spells, an attack after each"""
    script, t = [], 0.0
    for s in order:
        if known:
            script.append((t, "AA" if s == "A" else s))
            t += STEP
        else:
            script += [(t, s), (t + STEP, "AA")]
            t += 2 * STEP
    if recast:  # press the key again a moment later, for abilities whose second press does something
        script += [(t_ + 0.25, a + "+") for t_, a in script if a != "AA" and any(ev["when"] == "recast" for ev in model["abilities"][a].get("events", []))]
    sim = Rec(model, STATS, TARGET, RANKS, inputs)
    sim.run(sorted(script), until=WINDOW)
    return sim


KNOWN_NAMES = set(STATS) | {"rank", "dmg", "dmg_type", "pre", "post", "min", "max", "abs", "by_level", "True", "False", "None", "armor_pen_pct",
                                 "floor", "ceil", "round", "level", "crit", "t_bHP", "lerp_level"}


def free_inputs(model):
    """names that conditions test but nothing in the model sets: "did the hook land", "was the wall hit", "seconds charged".
    The simulator reads an unset name as 0, which silently turned off every effect behind such a condition."""
    names = set()
    for ab in model["abilities"].values():
        for ev in ab.get("events", []):
            # conditions, and damage amounts that multiply by a count nothing sets ("feathers_hit", "shots_hit")
            for expr in ([ev["if"]] if "if" in ev else []) + [ef.get("amount") for ef in ev.get("do", []) if ef["type"] == "damage"]:
                try:
                    names |= names_and_numbers(expr)[0]
                except (SyntaxError, TypeError):
                    pass
    return sorted(n for n in names if n not in KNOWN_NAMES and n not in model.get("state", {}) and not n.startswith("t_"))


def best_case(model, order, known=False):
    """the same combo with everything going right: each free condition set to whichever of 0 / 1 / 3 gets most out of the
    combo (damage first, then seconds of hard control), and second presses used if they add anything"""
    def value(sim):
        return (round(sum(r[2] for r in sim.rec if r[0] == "dmg")), sum(r[2] for r in sim.rec if r[0] == "cc" and r[3] in HARD))
    inputs, recast = {}, False
    best = run(model, order, known)
    conds = " ".join(str(ev.get("if", "")) for ab in model["abilities"].values() for ev in ab.get("events", []))
    for n in free_inputs(model)[:24]:
        # 1 = "yes" or "one". A larger number only where a condition asks for one ("charge_time >= 2.5"): putting 3 into
        # a multiplier ("charge_ratio", a level interpolation) would invent damage.
        for v in (1, 3) if re.search(rf"\b{n}\s*>=?\s*(?:[2-9]|1\.\d)", conds) else (1,):
            try:
                sim = run(model, order, known, {**inputs, n: v})
            except Exception:
                continue
            if value(sim) > value(best):
                best, inputs = sim, {**inputs, n: v}
    try:
        sim = run(model, order, known, inputs, recast=True)
        if value(sim) > value(best):
            best = sim
    except Exception:
        pass
    return best


def profile(model, patch_range=None, known=None, only=None):
    # League: Q W E R; Dota: also D F G H and Invoker's X1... (never passives P or a League ability's second form Q2)
    slots = [s for s in model["abilities"] if s[0] in "QWERDFGH" and len(s) == 1 or s[0] == "X"]
    best, best_d = None, -1
    if known and all(a == "A" or a in model["abilities"] for a in known):
        try:
            best, best_order = best_case(model, known, known=True), tuple(known)
        except Exception:
            best = None
    source = "known" if best is not None else "searched"
    for order in itertools.permutations(slots) if best is None else ():
        try:
            sim = run(model, order)
        except Exception:
            continue
        d = sum(r[2] for r in sim.rec if r[0] == "dmg")
        if d > best_d:
            best, best_d, best_order = sim, d, order
    if best is None:
        return None
    if source == "searched":
        best = best_case(model, best_order)
    R = best.rec
    dmg = [r for r in R if r[0] == "dmg"]
    tot = sum(r[2] for r in dmg) or 1
    cum, half = 0, WINDOW
    for r in sorted(dmg, key=lambda r: r[1]):
        cum += r[2]
        if cum >= tot / 2:
            half = r[1]
            break
    cc = [r for r in R if r[0] == "cc" and r[5] == "enemy"]

    def covered(items):
        """seconds during which at least one of these is active: ten short roots in a row are not ten times the control"""
        t_end, total = -1.0, 0.0
        for r in sorted(items, key=lambda r: r[1]):
            a, b = max(r[1], t_end), r[1] + r[2]
            if b > a:
                total += b - a
                t_end = b
        return min(total, WINDOW)
    # how far away the combo can start: the longest reach among abilities that move the champion or control an enemy
    ranges = []
    for s in [x for x in slots if only is None or x in only]:  # a small combo reaches as far as the abilities in it
        ab = model["abilities"][s]
        kinds = {ef["type"] for ev in ab.get("events", []) for ef in ev.get("do", [])}
        r = reach(ab.get("cast", {}).get("range")) or (patch_range or {}).get(s)
        if r and kinds & {"move", "cc"}:
            ranges.append(min(r, 3000))
    v = {
        "dmg3": sum(r[2] for r in dmg if r[1] <= 3), "dmg6": tot if dmg else 0,
        "magic": sum(r[2] for r in dmg if r[3] == "magic") / tot, "physical": sum(r[2] for r in dmg if r[3] == "physical") / tot,
        "true": sum(r[2] for r in dmg if r[3] == "true") / tot, "area_dmg": sum(r[2] for r in dmg if r[5]) / tot,
        "from_attacks": sum(r[2] for r in dmg if r[4] == "AA") / tot,
        "hard_cc": covered([r for r in cc if r[3] in HARD]), "hard_cc_area": covered([r for r in cc if r[3] in HARD and r[4] == "area"]),
        "soft_cc": covered([r for r in cc if r[3] not in HARD]),
        "self_buffs": len({r[2] for r in R if r[0] == "selfbuff"}),
        "stealth": float(any(r[0] == "status" and r[3] == "self" and str(r[2]) in ("stealth", "camouflage", "invisible") for r in R)),
        "dashes": sum(r[0] == "move" and r[3] == "self" for r in R), "displace": sum(r[0] == "move" and r[3] == "enemy" for r in R),
        "sustain": sum(r[2] for r in R if r[0] in ("heal", "shield") and r[3] == "self"),
        "ally": sum((r[0] in ("heal", "shield") and r[3] == "ally") or r[0] == "allybuff" for r in R),
        "immune": sum(r[0] == "status" and r[3] == "self" and str(r[2]) not in ("revealed", "stealth") for r in R),
        "reach": max(ranges or [0]), "half_time": half,
    }
    curve = [[round(r[1], 2), round(r[2]), r[3][0], r[4]] for r in sorted(dmg, key=lambda r: r[1])]
    marks = [[round(r[1], 2), r[3], round(r[2], 2), r[4]] for r in cc] + [[round(r[1], 2), "move:" + str(r[2]), 0, r[3]] for r in R if r[0] == "move"]
    return {"order": list(best_order), "source": source, "v": {k: round(float(x), 3) for k, x in v.items()}, "curve": curve, "marks": sorted(marks)[:20]}


# What the combo does to the fight. Two measures are kept out after testing: the number of kinds of self-buff (bookkeeping,
# it pulled apart champions whose combos do the same thing) and the number of forced moves (already in the hard control).
SIM_DIMS = ["dmg6", "half_time", "area_dmg", "from_attacks", "magic", "hard_cc", "hard_cc_area", "soft_cc", "dashes", "reach",
            "sustain", "ally", "stealth", "immune"]


def similarity(profiles, champs):
    """-> champion x champion matrix in [0, 1] from the combo profiles: each measure on a comparable scale, then cosine.
    Left out on purpose: the physical and true damage shares (with the magic share they would count damage type three
    times) and the 3-second damage (nearly the same as the 6-second one)."""
    M = np.array([[profiles[c]["v"][d] for d in SIM_DIMS] for c in champs], float)
    for j, d in enumerate(SIM_DIMS):
        if d in ("dmg6", "sustain"):
            M[:, j] = np.log1p(M[:, j])
        if d == "reach":
            M[:, j] = np.minimum(M[:, j], 1500)
        if d in ("hard_cc", "hard_cc_area", "soft_cc", "dashes", "displace", "ally", "immune", "self_buffs"):
            M[:, j] = np.sqrt(M[:, j])
    Z = (M - M.mean(0)) / (M.std(0) + 1e-9)
    Z = np.clip(Z, -2.5, 2.5)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
    return (1 + Z @ Z.T) / 2


UNIT_DIMS = ["dmg6", "area_dmg", "magic", "hard_cc", "hard_cc_area", "soft_cc", "dashes", "reach", "sustain", "ally", "stealth", "immune"]


def unit_similarity(profiles, champs, mode="all", vectors=False):
    """Champion x champion from the small combos players actually use.

    Every champion has a set of units: each of Q W E R on its own, and each small combo (Jarvan's E-Q, Amumu's Q into R,
    Caitlyn's E-Q-attack) played through the simulator as if it were one ability. A unit is described by what it does:
    damage, how much of it is area, hard and soft control, whether it carries the champion in, from how far, and so on.
    Two champions are alike when the things one of them does have a counterpart among the things the other does,
    whether that counterpart is one button or three: Malphite's R next to Amumu's Q-R.
      mode "mini"  what is looked up are a champion's small combos (its single abilities if it has none)
      mode "all"   every unit is looked up
    A unit that does a lot (a long-range engage with area control) counts for more than one that does little
    (a poke and an attack): each is weighted by how far it stands from the average unit."""
    U, owner, is_mini = [], [], []
    for i, c in enumerate(champs):
        for u in profiles[c].get("units", []):
            U.append([u["v"][d] for d in UNIT_DIMS]); owner.append(i); is_mini.append(u["mini"])
    M = np.array(U, float)
    owner, is_mini = np.array(owner), np.array(is_mini)
    for j, d in enumerate(UNIT_DIMS):
        if d in ("dmg6", "sustain"):
            M[:, j] = np.log1p(M[:, j])
        if d == "reach":
            M[:, j] = np.minimum(M[:, j], 1500)
        if d in ("hard_cc", "hard_cc_area", "soft_cc", "dashes", "ally", "immune"):
            M[:, j] = np.sqrt(M[:, j])
    Z = np.clip((M - M.mean(0)) / (M.std(0) + 1e-9), -2.5, 2.5)
    wt = np.linalg.norm(Z, axis=1)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
    S = (1 + Z @ Z.T) / 2
    n = len(champs)
    idx = [np.nonzero(owner == i)[0] for i in range(n)]
    ask = [(ix[is_mini[ix]] if mode == "mini" and is_mini[ix].any() else ix) for ix in idx]
    D = np.zeros((n, n))
    for a in range(n):
        if not len(ask[a]):
            continue
        for b in range(n):
            if len(idx[b]):
                D[a, b] = (wt[ask[a]] * S[np.ix_(ask[a], idx[b])].max(1)).sum() / (wt[ask[a]].sum() + 1e-9)
    out = (D + D.T) / 2
    np.fill_diagonal(out, 1)
    return (out, S, owner, Z) if vectors else (out, S, owner)


if __name__ == "__main__":
    MODELS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
    kf = MODELS.parent / "data" / "combos.json"
    KNOWN = json.load(open(kf, encoding="utf-8"))["combos"] if kf.exists() else {}
    MINI = json.load(open(kf, encoding="utf-8")).get("mini", {}) if kf.exists() else {}
    out, failed = {}, []
    AB = json.load(open(OUT / "abilities.json", encoding="utf-8"))["abilities"]
    PR = {}
    for r in AB:
        PR.setdefault(r["champion"], {})[r["slot"]] = r.get("range")
    for f in sorted(MODELS.glob("*.json")):
        m = load(f)
        p = profile(m, PR.get(m["champion"]), KNOWN.get(m["champion"]))
        if p is None:
            failed.append(f.stem)
        else:
            # units: each ability on its own, then each small combo as if it were one ability
            units = []
            for seq, mini in [([k], False) for k in "QWER" if k in m["abilities"]] + [(q, True) for q in MINI.get(m["champion"], [])]:
                if not all(a == "A" or a in m["abilities"] for a in seq):
                    continue
                try:
                    u = profile(m, PR.get(m["champion"]), list(seq), only=set(seq))
                except Exception:
                    u = None
                if u and u["source"] == "known":
                    units.append({"seq": list(seq), "mini": mini, "v": u["v"]})
            p["units"] = units
            out[m["champion"]] = p
    # each unit's place among all units, ready for the page to compare two of them: similarity = (1 + dot) / 2
    _, _, _, ZN = unit_similarity(out, sorted(out), vectors=True)
    k = 0
    for c in sorted(out):
        for u in out[c]["units"]:
            u["z"] = [round(float(x), 3) for x in ZN[k]]
            k += 1
    json.dump({"unit_dims": UNIT_DIMS, "dims": DIMS, "dims_zh": DIMS_ZH, "window": WINDOW, "target": TARGET, "champions": out},
              open(OUT / "combo.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(out)} 个英雄跑出了连招（其中 {sum(p['source'] == 'known' for p in out.values())} 个用的是整理好的常用连招）；失败 {failed}")
    for c in ("Malphite", "Amumu", "Zed", "Soraka", "Blitzcrank", "Thresh", "Jhin"):
        if c in out:
            print(c, "".join(out[c]["order"]), out[c]["v"])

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
import combo

MODELS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
STATS = dict(AD=200, bAD=120, AP=100, HP=2500, bHP=800, level=13, armor=80, MR=50, AS=1.0, MS=345, mana=1000,
             max_mana=1000, cur_hp=2500, missing_hp=0, hp_pct=1)
CAPS = nc.CAPS
SLOTS = "PQWER"
W_UNWANTED, W_CLASS, W_REACH, W_COUPLED, W_BALANCE, W_SHAPE = 1.5, 0.4, 0.4, 0.7, 2.0, 0.3
SHAPE = {}  # per key, how many capabilities an ability on it usually carries; filled in main()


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
                         "refs": refs, "year": year[c], "atoms": r["atoms"], "hit": int(direct_damage(m["abilities"][r["key"]]) is not None)})
    return pool


def assemble(pool, want, cls, melee, ban=(), band=None, plain=0.0):
    """want: list of 0/1 per capability. -> five pool entries (P Q W E R), from five different champions.
    band: (low, high) of estimated rotation damage usual for the class; a complete kit outside it is marked down
    by how far outside it is, in band widths.
    Deterministic: fill R, Q, W, E, P in that order with the best addition, then keep replacing single abilities
    while that improves the score. Ties go to the earlier pool entry."""
    n = len(want)
    fits = {s: [i for i, a in enumerate(pool) if a["c"] not in ban and (a["s"] == s if s in "PR" else a["s"] in "QWE")] for s in SLOTS}
    own = [W_CLASS * (a["cls"] == cls) + W_REACH * (a["melee"] == melee) - W_COUPLED * a["coupled"] for a in pool]
    # The realism test in main() could tell drafts from real kits mostly by a thin passive and an overloaded ultimate.
    # So: a passive with fewer capabilities than passives usually have, or an ultimate with more than ultimates usually
    # have, counts against the kit. (Pulling every key towards its usual size made drafts easier to tell, not harder.)
    shape = lambda s_, i: (-W_SHAPE * max(0.0, SHAPE.get("P", 0) - len(pool[i]["caps"])) if s_ == "P" else
                           -W_SHAPE * max(0.0, len(pool[i]["caps"]) - SHAPE.get("R", 99)) if s_ == "R" else 0.0)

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
        if band and len(pick) == 5:
            d = plain + sum(pool[i]["dmg"] for i in pick)
            v -= W_BALANCE * max(0.0, band[0] - d, d - band[1]) / max(1.0, band[1] - band[0])
        return v

    pick = {}
    for s in "RQWEP":
        best, bv = None, -1e9
        for i in fits[s]:
            if any(pool[i]["c"] == pool[k]["c"] for k in pick.values()):
                continue
            v = score(list(pick.values()) + [i]) + shape(s, i)
            if v > bv + 1e-9:
                best, bv = i, v
        pick[s] = best
    for _ in range(6):
        changed = False
        for s in "RQWEP":
            cur = score(list(pick.values())) + shape(s, pick[s])
            best, bv = pick[s], cur
            others = [k for t, k in pick.items() if t != s]
            for i in fits[s]:
                if i == pick[s] or any(pool[i]["c"] == pool[k]["c"] for k in others):
                    continue
                v = score(others + [i]) + shape(s, i)
                if v > bv + 1e-9:
                    best, bv = i, v
            if best != pick[s]:
                pick[s], changed = best, True
        if not changed:
            break
    # Q, W and E were filled from one shared pool, Q first, so Q got the richest ability. Put each of the three back on
    # the key it came from where that key is free (first arrangement with the most abilities at home wins).
    trio = [pick[s] for s in "QWE"]
    best, bn = (0, 1, 2), -1
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        home = sum(pool[trio[perm[k]]]["s"] == "QWE"[k] for k in range(3))
        if home > bn:
            best, bn = perm, home
    for k in range(3):
        pick["QWE"[k]] = trio[best[k]]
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


def _rerank(x, n_from, n_to):
    """per-rank lists written for one rank count, stretched or shrunk to another (ends kept, linear in between)"""
    def fit(v):
        if n_from == n_to or len(v) != n_from:
            return v
        out = list(np.interp(np.linspace(0, n_from - 1, n_to), range(n_from), v))
        return [round(float(u), 3) for u in out]
    if isinstance(x, list):
        if x and all(isinstance(u, (int, float)) and not isinstance(u, bool) for u in x):
            return fit(x)
        return [_rerank(u, n_from, n_to) for u in x]
    if isinstance(x, dict):
        return {k: _rerank(v, n_from, n_to) for k, v in x.items()}
    if isinstance(x, str):
        def sub(m_):
            v = [float(u) for u in m_.group(1).split(",")]
            return json.dumps(fit(v)) if len(v) == n_from else m_.group(0)
        return re.sub(r"\[\s*(-?[\d.]+(?:\s*,\s*-?[\d.]+)*)\s*\]", sub, x)
    return x


def merge_abilities(ca, ka, cb, kb):
    """A new ability: champion A's ability, with everything champion B's ability does added on top (B's events, inputs
    and internal states, its per-rank numbers refitted to A's rank count, clashing state names renamed). Returned as
    A's whole model with that one ability replaced, so it can be validated and simulated in a real kit."""
    A = json.load(open(MODELS / f"{ca}.json", encoding="utf-8"))
    B = json.load(open(MODELS / f"{cb}.json", encoding="utf-8"))
    a, b = A["abilities"][ka], copy.deepcopy(B["abilities"][kb])
    nA, nB = a.get("max_rank", 5), b.get("max_rank", 5)
    txt = json.dumps(b, ensure_ascii=False)
    for n_ in B.get("state", {}):
        if re.search(r"\b" + re.escape(n_) + r"\b", txt):
            new = n_ if n_ not in A["state"] else n_ + "_2"
            txt = re.sub(r"\b" + re.escape(n_) + r"\b", new, txt)
            A["state"][new] = B["state"][n_]
    b = _rerank(json.loads(txt), nB, nA)
    m = copy.deepcopy(a)
    m["events"] = list(a.get("events", [])) + list(b.get("events", []))
    m["inputs"] = {**b.get("inputs", {}), **a.get("inputs", {})}
    m["assumptions"] = [f"合成：{ca} 的 {ka} 加上 {cb} 的 {kb} 的全部效果"] + list(a.get("assumptions", []))
    A["abilities"][ka] = m
    A["champion"] = f"{ca}{ka}+{cb}{kb}"
    return A


def scale_damage(ab, k):
    """every damage amount of an ability times k (written into the formula, so it stays readable)"""
    for ev in ab.get("events", []):
        for ef in ev.get("do", []):
            if ef.get("type") == "damage" and "amount" in ef:
                ef["amount"] = f"({ef['amount']}) * {round(k, 3)}"


_KEY_DMG = {}


def key_damage(key):
    """average damage one ability on this key adds to an attack ([ability, attack] minus [attack]), over all kits"""
    if not _KEY_DMG:
        acc = {}
        for f in sorted(MODELS.glob("*.json")):
            mod = json.load(open(f, encoding="utf-8"))
            try:
                base = combo.profile(mod, None, ["A"])["v"]["dmg6"]
            except Exception:
                continue
            for k in "QWER":
                if k in mod["abilities"]:
                    try:
                        acc.setdefault(k, []).append(combo.profile(mod, None, [k, "A"])["v"]["dmg6"] - base)
                    except Exception:
                        pass
        _KEY_DMG.update({k: float(np.mean(v)) for k, v in acc.items()})
    return _KEY_DMG[key]


def balance_merge(m, ca, ka, cb, kb):
    """Adding two abilities' effects roughly doubles the damage. How much damage should the new ability have? Checked
    on abilities that first combined two features after 2016 / after 2019: their damage was predicted worst by the sum
    of the two parents (mean log error 1.32), better by the stronger parent (1.18), best by simply the average damage
    of earlier abilities on the same key, ignoring the parents (0.92). So the merged ability's damage is scaled, up
    or down (factor 0 to 3), until [ability, attack] adds the key's average damage to the attack.
    -> (model, factor, target damage of [ability, attack])"""
    if ka[0] not in "QWER":  # a passive is not cast: nothing to compare with, left as merged
        return m, 1.0, combo.profile(m, None, [ka, "A"])["v"]["dmg6"]
    A = json.load(open(MODELS / f"{ca}.json", encoding="utf-8"))
    target = combo.profile(A, None, ["A"])["v"]["dmg6"] + key_damage(ka[0])
    dmg = lambda k: combo.profile(_scaled(m, ka, k), None, [ka, "A"])["v"]["dmg6"]
    lo, hi = 0.0, 3.0
    if dmg(hi) <= target:
        return _scaled(m, ka, hi), hi, target
    for _ in range(14):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if dmg(mid) <= target else (lo, mid)
    return _scaled(m, ka, lo), lo, target


def _scaled(m, key, k):
    m2 = copy.deepcopy(m)
    scale_damage(m2["abilities"][key], k)
    return m2


def try_merge(ca, ka, cb, kb):
    """-> validator errors, simulator error, whether B's part fired (the simulator log grows), and the [ability,
    attack] outcome before and after"""
    m = merge_abilities(ca, ka, cb, kb)
    raw_dmg = combo.profile(m, None, [ka, "A"])["v"]["dmg6"]
    m, factor, target = balance_merge(m, ca, ka, cb, kb)
    errors, simerr = check(m)
    A = json.load(open(MODELS / f"{ca}.json", encoding="utf-8"))
    logs = []
    for mod in (A, m):
        sim = ml.Sim(mod, dict(STATS), dict(max_hp=3000, armor=80, MR=50), dict(P=1, Q=5, W=5, E=5, R=3))
        sim.run([(0, ka), (1, "AA"), (2, "AA")], until=8)
        logs.append(len(sim.log))
    v0 = combo.profile(A, None, [ka, "A"])["v"]
    v1 = combo.profile(m, None, [ka, "A"])["v"]
    keys = ("dmg6", "hard_cc", "soft_cc", "dashes", "reach", "sustain", "stealth", "immune")
    return {"errors": errors, "sim": simerr, "fires": logs[1] > logs[0], "factor": round(factor, 3), "raw_dmg": round(float(raw_dmg), 1), "target": round(float(target), 1),
            "before": {k: round(float(v0[k]), 1) for k in keys}, "after": {k: round(float(v1[k]), 1) for k in keys}}


LINK_SETTER, LINK_READER, LINK_BONUS, LINK_SECONDS = "QEW", "EQWR", 0.25, 4


def direct_damage(ab):
    """the first damage effect an ability deals when it is cast or lands -> (event, effect) or None"""
    for ev in ab.get("events", []):
        if ev.get("when") in ("cast", "hit", "after") and "state" not in ev:
            for ef in ev.get("do", []):
                if ef["type"] == "damage" and ml.hits_primary(ef.get("to")):
                    return ev, ef
    return None


def link_slots(kit):
    """which two keys get tied together: the mark goes on the first of Q E W that deals damage on hit, and is
    cashed in by the first of E Q W R (another key) that does. Same rule on the page."""
    setter = next((k for k in LINK_SETTER if kit[k].get("hit")), None)
    reader = next((k for k in LINK_READER if k != setter and kit[k].get("hit")), None) if setter else None
    return (setter, reader) if reader else None


def add_link(model, kit):
    """Write one new interaction into a draft, of the kind existing kits use most between two abilities: the first
    ability marks whoever it hits, the second deals extra damage to a marked target and uses the mark up.
    -> (setter key, reader key) or None when the draft has no two abilities that deal damage on hit."""
    pair = link_slots(kit)
    if not pair:
        return None
    setter, reader = pair
    ev_s, _ = direct_damage(model["abilities"][setter])
    ev_r, ef_r = direct_damage(model["abilities"][reader])
    model["state"]["draft_mark"] = {"kind": "mark", "on": "target", "duration": LINK_SECONDS, "desc": f"{setter} 命中后留下的标记，{reader} 命中时消耗"}
    bonus = {"when": ev_r["when"], "if": "draft_mark", "desc": f"目标带有 {setter} 的标记时",
             "do": [{"type": "damage", "dtype": ef_r["dtype"], "to": "target", "amount": f"{LINK_BONUS} * ({ef_r['amount']})"},
                    {"type": "state", "op": "clear", "name": "draft_mark"}]}
    if "t" in ev_r:
        bonus["t"] = ev_r["t"]
    model["abilities"][reader]["events"].append(bonus)  # before the setter's own mark is added, in case both are one event
    ev_s["do"].append({"type": "state", "op": "set", "name": "draft_mark"})
    return pair


def mine_links():
    """how existing kits tie abilities together through a mark or a stack: one ability puts it on, another reads it"""
    import collections
    kinds, pairs, uses, linked, kits = collections.Counter(), collections.Counter(), collections.Counter(), [], 0
    for f in sorted(MODELS.glob("*.json")):
        m = json.load(open(f, encoding="utf-8"))
        kits += 1
        found = False
        for n_, st in m.get("state", {}).items():
            if st.get("kind") not in ("mark", "stack"):
                continue
            S, R = set(), set()
            for k, ab in m["abilities"].items():
                if len(k) != 1:
                    continue
                for ev in ab.get("events", []):
                    if any(ef["type"] == "state" and ef.get("name") == n_ and ef.get("op") in ("set", "add") for ef in ev.get("do", [])):
                        S.add(k)
                    rest = [ef for ef in ev.get("do", []) if ef["type"] != "state"]
                    txt = json.dumps({"if": ev.get("if"), "do": rest}, ensure_ascii=False)
                    if re.search(rf"\b{re.escape(n_)}\b", txt):
                        R.add(k)
                        if rest and (k not in S or len(S) > 1):
                            uses[rest[0]["type"]] += 1
            cross = [(a, b) for a in S for b in R if a != b]
            if cross:
                found = True
                kinds[st["kind"]] += 1
                pairs.update(cross)
        if found:
            linked.append(m["champion"])
    return {"kits": kits, "linked": len(linked), "kinds": dict(kinds), "pairs": [[a, b, n_] for (a, b), n_ in pairs.most_common(8)],
            "uses": dict(uses.most_common(5))}


def realism(pool, by_c, Y, DD, plain, norms, raw=False):
    """Can a classifier tell drafts from real kits? One draft per real champion (its own class, reach and capability
    list, its own abilities off limits), described by what a reader of the kit would see: how many abilities carry
    each capability, how much sits on each key, damage, control, cooldowns. 0.5 = cannot tell, 1 = always can.
    How tied together the abilities are is left out: drafts are built from stand-alone abilities on purpose."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    n = len(CAPS)
    full = sorted(Y)

    def feats(kit):
        per = [len(kit[s]["caps"]) for s in SLOTS]
        d = [kit[s]["dmg"] for s in SLOTS]
        return ([sum(j in kit[s]["caps"] for s in SLOTS) for j in range(n)] + per +
                [sum(per), float(np.std(per)), sum(d), max(d) / (sum(d) + 1), sum(kit[s]["cc"] for s in SLOTS),
                 float(np.mean([kit[s]["cd"] for s in "QWE"])), kit["R"]["cd"], sum(kit[s]["hit"] for s in "QWER"), sum(kit[s]["sus"] for s in SLOTS)])
    fn = ["带「" + k + "」的技能数" for k in CAPS] + [f"{s} 上的能力数" for s in SLOTS] + ["能力总数", "各键能力数的差异", "总伤害", "最大单技能伤害占比", "硬控合计", "小技能平均冷却", "大招冷却", "命中即伤害的主动技能数", "回复护盾"]
    drafts = {}
    for c in full:
        cls, melee = DD[c]["tags"][0], int(DD[c]["stats"]["attackrange"] < 300)
        drafts[c] = assemble(pool, Y[c], cls, melee, ban={c}, band=(norms[cls]["dmg"][0], norms[cls]["dmg"][2]), plain=plain)
    X = np.array([feats(by_c[c]) for c in full] + [feats(drafts[c]) for c in full], float)
    y = np.array([0] * len(full) + [1] * len(full))
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    p = cross_val_predict(LogisticRegression(C=0.3, max_iter=2000), Z, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    m = LogisticRegression(C=0.3, max_iter=2000).fit(Z, y)
    tell = [[fn[j], round(float(X[y == 0, j].mean()), 2), round(float(X[y == 1, j].mean()), 2)] for j in np.argsort(-np.abs(m.coef_[0]))[:6]]
    used = {}
    for k in drafts.values():
        for s in SLOTS:
            used[(k[s]["c"], k[s]["s"])] = used.get((k[s]["c"], k[s]["s"]), 0) + 1
    if raw:
        return full, p
    return {"auc": round(float(roc_auc_score(y, p)), 3), "tell": tell, "distinct": len(used), "slots": 5 * len(full), "most_used": max(used.values())}


def reads_as(pool, by_c, Y, DD, plain, year, norms_of):
    """What class does a kit read as? A classifier on what the page knows about a draft (how many abilities carry each
    capability, melee or ranged, estimated damage, hard control, sustain). Tested on 2016+ and 2019+ kits: real kits,
    and drafts built for them from earlier abilities only. The page uses the model fitted on all kits as a live hint."""
    from sklearn.linear_model import LogisticRegression
    n = len(CAPS)
    full = sorted(Y)
    classes = sorted({DD[c]["tags"][0] for c in full})
    mel = lambda c: int(DD[c]["stats"]["attackrange"] < 300)

    def f(kit, melee):
        return [sum(j in kit[s]["caps"] for s in SLOTS) for j in range(n)] + [float(melee), float(np.log1p(max(0.0, plain + sum(kit[s]["dmg"] for s in SLOTS)))),
                                                                              sum(kit[s]["cc"] for s in SLOTS), float(np.log1p(sum(kit[s]["sus"] for s in SLOTS)))]

    def fit(cs):
        X = np.array([f(by_c[c], mel(c)) for c in cs])
        mu, sd = X.mean(0), X.std(0) + 1e-9
        return LogisticRegression(C=0.3, max_iter=3000).fit((X - mu) / sd, [classes.index(DD[c]["tags"][0]) for c in cs]), mu, sd
    tests = {}
    for split in (2016, 2019):
        trc, tec = [c for c in full if year[c] < split], [c for c in full if year[c] >= split]
        old = [a for a in pool if a["year"] < split]
        m, mu, sd = fit(trc)
        nm = norms_of(trc)
        pr = lambda kit, c: m.predict_proba((np.array([f(kit, mel(c))]) - mu) / sd)[0]
        real = [classes[int(np.argmax(pr(by_c[c], c)))] == DD[c]["tags"][0] for c in tec]
        dr = []
        for c in tec:
            t_ = DD[c]["tags"][0]
            k = assemble(old, Y[c], t_, mel(c), band=(nm[t_]["dmg"][0], nm[t_]["dmg"][2]), plain=plain)
            dr.append(classes[int(np.argmax(pr(k, c)))] == t_)
        tests[str(split)] = {"n": len(tec), "real": round(float(np.mean(real)), 3), "draft": round(float(np.mean(dr)), 3)}
    m, mu, sd = fit(full)
    return {"classes": [classes[i] for i in m.classes_], "coef": np.round(m.coef_, 4).tolist(), "intercept": np.round(m.intercept_, 4).tolist(),
            "mu": np.round(mu, 4).tolist(), "sd": np.round(sd, 4).tolist(), "tests": tests}


def check(model):
    """-> (validator errors, simulator error or None, damage of a Q W E R combo with attacks)"""
    errors, _ = ml.validate(model)
    try:
        sim = ml.Sim(model, dict(STATS), dict(max_hp=3000, armor=80, MR=50), dict(P=1, Q=5, W=3, E=3, R=2))
        sim.run([(0, "Q"), (0.5, "W"), (1, "E"), (1.5, "AA"), (2, "R"), (3, "AA")], until=15)
        return errors, None
    except Exception as x:
        return errors, f"{type(x).__name__}: {x}"


FULL = ["Q", "A", "W", "E", "R", "A"]


def outcome(model, order=FULL, full=False):
    """what a full rotation does against the reference dummy -> (damage in 6 s, seconds of hard crowd control)"""
    v = combo.profile(model, None, order)["v"]
    return (v["dmg6"], v["hard_cc"], v["sustain"]) if full else (v["dmg6"], v["hard_cc"])


def solo_numbers(pool):
    """per ability, what it adds on its own in its donor's kit: (damage, hard CC seconds) of [ability, attack, attack]
    minus two plain attacks. A passive's share is whatever the donor's two attacks do beyond the usual.
    Lets the page estimate a draft's output without a simulator; main() measures how far off that is."""
    base = {}
    for a in pool:
        if a["c"] not in base:
            m = json.load(open(MODELS / f"{a['c']}.json", encoding="utf-8"))
            base[a["c"]] = (m, outcome(m, ["A", "A"], True))
    plain = float(np.median([b[1][0] for b in base.values()]))
    for a in pool:
        m, (d0, c0, h0) = base[a["c"]]
        if a["s"] == "P":
            a["dmg"], a["cc"], a["sus"] = round(d0 - plain, 1), round(c0, 2), round(h0)
        else:
            d, c, h = outcome(m, [a["s"], "A", "A"], True)
            a["dmg"], a["cc"], a["sus"] = round(d - d0, 1), round(max(0.0, c - c0), 2), round(max(0.0, h - h0))
    return plain


def estimate(kit, plain):
    return plain + sum(kit[s]["dmg"] for s in SLOTS), sum(kit[s]["cc"] for s in SLOTS)


MOB = list(CAPS).index("mobility")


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

    for s_ in SLOTS:
        SHAPE[s_] = float(np.median([len(a["caps"]) for a in pool if a["s"] == s_]))
    plain = solo_numbers(pool)
    AB0 = {(r["champion"], r["slot"]): r for r in D["AB"]}
    for a in pool:  # first-rank cooldown from the patch data
        cd = (AB0.get((a["c"], a["s"])) or {}).get("cd") or []
        a["cd"] = float(cd[0]) if cd and cd[0] else 0.0
    by_c = {c: {a["s"]: a for a in pool if a["c"] == c} for c in D["champs"]}
    # the same estimate on real kits gives the norm per class that a draft is held against
    est_real = {c: estimate(k, plain) for c, k in by_c.items() if set(k) == set(SLOTS)}

    def norms_of(cs):
        out_ = {}
        for t_ in sorted({DD[c]["tags"][0] for c in est_real}):
            dm = [est_real[c][0] for c in cs if c in est_real and DD[c]["tags"][0] == t_]
            cc = [est_real[c][1] for c in cs if c in est_real and DD[c]["tags"][0] == t_]
            ks = [by_c[c] for c in cs if c in est_real and DD[c]["tags"][0] == t_]
            qs = lambda v, r=1: [round(float(np.quantile(v, q)), r) for q in (0.1, 0.5, 0.9)]
            out_[t_] = {"dmg": [round(float(np.quantile(dm, q))) for q in (0.1, 0.5, 0.9)], "cc": [round(float(np.quantile(cc, q)), 2) for q in (0.1, 0.5, 0.9)], "n": len(dm),
                        "cd": qs([np.mean([k[x]["cd"] for x in "QWE" if k[x]["cd"]] or [0]) for k in ks]), "ult_cd": qs([k["R"]["cd"] for k in ks if k["R"]["cd"]]),
                        "sus": qs([sum(k[x]["sus"] for x in SLOTS) for k in ks], 0), "moves": qs([sum(MOB in k[x]["caps"] for x in SLOTS) for k in ks], 0)}
        return out_
    norms = norms_of(D["champs"])
    from sklearn.linear_model import LogisticRegression
    classes = sorted({t_ for c in D["champs"] for t_ in DD[c]["tags"]})
    BX = {c: nc.brief_vector(c, DD, D["play"][1], classes) for c in D["champs"]}
    rng = np.random.default_rng(0)
    res, rows = {}, []
    for split in (2016, 2019, 2022):
        old = [a for a in pool if a["year"] < split]
        oldc = sorted({a["c"] for a in old})
        t = {"n": 0, "valid": 0, "runs": 0, "caps": [], "caps_nearest": [], "draft": [], "nearest": [], "random": [], "oracle": [],
             "brief_only": [], "brief_nearest": [], "in_band": [], "est": [], "act": []}
        trc = [c for c in D["champs"] if year[c] < split]
        partial = {}
        lk = {"n": 0, "linked": 0, "valid": 0, "runs": 0, "fires": 0, "gain": []}
        nold = norms_of(trc)  # the band a draft is steered into comes from earlier kits only
        Xtr, Ytr = np.array([BX[c] for c in trc]), np.array([Y[c] for c in trc])
        clf = [LogisticRegression(C=0.5, max_iter=500).fit(Xtr, Ytr[:, j]) if 3 < Ytr[:, j].sum() < len(trc) - 3 else None for j in range(len(names))]
        guess = lambda c: [int(m.predict_proba([BX[c]])[0, 1] > 0.5) if m else int(Ytr[:, j].mean() > 0.5) for j, m in enumerate(clf)]
        for c in D["champs"]:
            if year[c] < split:
                continue
            cls, melee = DD[c]["tags"][0], int(DD[c]["stats"]["attackrange"] < 300)
            band = (nold[cls]["dmg"][0], nold[cls]["dmg"][2])
            kit = assemble(old, Y[c], cls, melee, band=band, plain=plain)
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
            # end to end: nothing but the brief. The capability list is guessed, the kit assembled from the guess.
            g = guess(c)
            kit2 = assemble(old, g, cls, melee, band=band, plain=plain)
            t["brief_only"].append(sim(kit_atoms(to_model(kit2)), real[c]))
            near2 = max(oldc, key=lambda d: -float(np.abs(np.array(BX[d]) - np.array(BX[c])).sum()))
            t["brief_nearest"].append(sim(real[near2], real[c]))
            # one new interaction written into the draft: does the model still hold together, and does the link do anything
            if split == 2019:
                m2 = to_model(kit)
                pair = add_link(m2, kit)
                lk["n"] += 1
                if pair:
                    e2, c2 = check(m2)
                    d0_, d1_ = outcome(model)[0], (outcome(m2)[0] if c2 is None else 0)
                    lk["linked"] += 1; lk["valid"] += not e2; lk["runs"] += c2 is None; lk["fires"] += d1_ > d0_ + 1
                    lk["gain"].append(d1_ / max(d0_, 1) - 1)
            # in between: the designer settles only the k capabilities the brief says least about, the tool guesses the rest
            if split == 2019:
                pr_ = np.array([m.predict_proba([BX[c]])[0, 1] if m else Ytr[:, j].mean() for j, m in enumerate(clf)])
                unsure = np.argsort(np.abs(pr_ - 0.5))
                for k_ in (3, 6, 10):
                    g2 = list(g)
                    for j in unsure[:k_]:
                        g2[j] = Y[c][j]
                    partial.setdefault(k_, []).append(sim(kit_atoms(to_model(assemble(old, g2, cls, melee, band=band, plain=plain))), real[c]))
            # balance: is the estimate close to what the simulator says, and does the draft land in its class's usual range
            if crash is None:
                e_d, e_c = estimate(kit, plain)
                a_d, a_c = outcome(model)
                t["est"].append(e_d); t["act"].append(a_d)
                t["in_band"].append(band[0] <= a_d <= band[1])  # judged on the simulator's figure, not the estimate
            if split == 2019:
                rows.append({"champion": c, "year": year[c], "kit": {s: [kit[s]["c"], kit[s]["s"]] for s in SLOTS}, "caps": round(float(t["caps"][-1]), 2),
                             "draft": round(t["draft"][-1], 2), "nearest": [near, round(t["nearest"][-1], 2)], "errors": errors[:2], "crash": crash})
        est, act = np.array(t.pop("est")), np.array(t.pop("act"))
        res[str(split)] = {k: (round(float(np.mean(v)), 3) if isinstance(v, list) else v) for k, v in t.items()}
        if lk["n"]:
            lk["gain"] = round(float(np.median(lk["gain"])), 3) if lk["gain"] else 0
            res[str(split)]["link"] = lk
        if partial:
            res[str(split)]["partial"] = {str(k_): round(float(np.mean(v)), 3) for k_, v in partial.items()}
        res[str(split)]["est_corr"] = round(float(np.corrcoef(est, act)[0, 1]), 2)
        res[str(split)]["est_err"] = round(float(np.median(np.abs(est / np.maximum(act, 1) - 1))), 3)
        res[str(split)]["beats_nearest"] = round(float(np.mean(np.array(t["draft"]) > np.array(t["nearest"]))), 3)
        print(split, res[str(split)])
    for r in rows[:8]:
        print(" ", zh[r["champion"]], r["year"], {s: zh[k[0]] + k[1] for s, k in r["kit"].items()}, "能力一致", r["caps"], "像本尊", r["draft"], "最近先例", zh[r["nearest"][0]], r["nearest"][1], r["errors"], r["crash"])
    AB = {(r["champion"], r["slot"]): r for r in D["AB"]}
    # the estimate against the simulator on the real kits themselves
    ra = {c: outcome(json.load(open(MODELS / f"{c}.json", encoding="utf-8"))) for c in est_real}
    e_, a_ = np.array([est_real[c][0] for c in est_real]), np.array([ra[c][0] for c in est_real])
    res["estimate_real"] = {"corr": round(float(np.corrcoef(e_, a_)[0, 1]), 2), "err": round(float(np.median(np.abs(e_ / np.maximum(a_, 1) - 1))), 3)}
    print("估算对模拟（真实技能组）", res["estimate_real"], "各定位常见范围", norms)
    Yfull = {c: Y[c] for c in est_real}
    W0 = W_SHAPE  # the realism test with and without the passive / ultimate rule
    globals()["W_SHAPE"] = 0.0
    before = realism(pool, by_c, Yfull, DD, plain, norms)
    globals()["W_SHAPE"] = W0
    real_ = realism(pool, by_c, Yfull, DD, plain, norms)
    real_["before"] = before["auc"]
    # The rule's strength was picked by this same test. Honest figure: split the champions in two, pick the strength
    # that best fools the classifier on one half, read the score on the other half, and the other way round.
    from sklearn.metrics import roc_auc_score
    runs = {}
    for w_ in (0.0, 0.3, 0.6, 1.0):
        globals()["W_SHAPE"] = w_
        runs[w_] = realism(pool, by_c, Yfull, DD, plain, norms, raw=True)
    globals()["W_SHAPE"] = W0
    fl = runs[0.0][0]
    half = [np.array([i % 2 == h for i in range(len(fl))]) for h in (0, 1)]
    auc_on = lambda w_, m_: roc_auc_score(np.r_[np.zeros(m_.sum()), np.ones(m_.sum())], np.r_[runs[w_][1][:len(fl)][m_], runs[w_][1][len(fl):][m_]])
    held = []
    for a_, b_ in ((0, 1), (1, 0)):
        pick = min(runs, key=lambda w_: abs(auc_on(w_, half[a_]) - 0.5))
        held.append((pick, auc_on(pick, half[b_]), auc_on(0.0, half[b_])))
    real_["held"] = {"auc": round(float(np.mean([h[1] for h in held])), 3), "before": round(float(np.mean([h[2] for h in held])), 3), "picked": [h[0] for h in held]}
    print("真假分辨（一半选、另一半测）", real_["held"])
    print("真假分辨：不管各键轻重时 AUC", before["auc"], before["tell"][:4], "| 现在", real_)
    ra = reads_as(pool, by_c, Yfull, DD, plain, year, norms_of)
    print("草稿读起来像什么定位", ra["tests"])
    merges = []
    nxp = OUT / "newchamp.json"
    for g in (json.load(open(nxp, encoding="utf-8")).get("next", {}).get("list", []) if nxp.exists() else []):
        if len(g.get("merge", [])) == 2:
            (ca, ka), (cb, kb) = g["merge"]
            r_ = try_merge(ca, ka, cb, kb)
            merges.append({"a": g["a"], "b": g["b"], "from": g["merge"], "valid": not r_["errors"], "errors": r_["errors"][:3],
                           "runs": r_["sim"] is None, "fires": r_["fires"], "before": r_["before"], "after": r_["after"],
                           "factor": r_["factor"], "raw_dmg": r_["raw_dmg"], "target": r_["target"]})
    print("合成技能", len(merges), "校验通过", sum(m_["valid"] for m_ in merges), "能跑", sum(m_["runs"] for m_ in merges), "第二个技能的效果触发", sum(m_["fires"] for m_ in merges),
          "调低", sum(m_["factor"] < 0.99 for m_ in merges), "调高", sum(m_["factor"] > 1.01 for m_ in merges),
          "调后在目标 ±5% 内", sum(abs(m_["after"]["dmg6"] - m_["target"]) <= 0.05 * m_["target"] for m_ in merges), "各键平均", {k: round(v) for k, v in _KEY_DMG.items()})
    for m_ in merges:
        if not m_["valid"] or not m_["fires"]:
            print("   ", m_["from"], m_["errors"], "触发" if m_["fires"] else "未触发")
    mined = mine_links()
    print("现有技能组的跨技能联动", mined, "草稿加联动", res["2019"].get("link"))
    out = {"merges": merges, "reads_as": ra, "realism": real_, "shape": SHAPE, "links": {**mined, "bonus": LINK_BONUS, "seconds": LINK_SECONDS, "setter": LINK_SETTER, "reader": LINK_READER}, "plain": plain, "norms": norms, "caps": names, "weights": {"unwanted": W_UNWANTED, "cls": W_CLASS, "reach": W_REACH, "coupled": W_COUPLED, "balance": W_BALANCE, "shape": W_SHAPE}, "tests": res, "examples": rows,
           "pool": [{"c": a["c"], "s": a["s"], "caps": a["caps"], "cls": a["cls"], "melee": a["melee"], "coupled": a["coupled"], "dmg": a["dmg"], "cc": a["cc"], "sus": a["sus"], "cd": a["cd"], "hit": a["hit"],
                     "name": (AB.get((a["c"], a["s"])) or {}).get("name_zh") or a["s"]} for a in pool]}
    json.dump(out, open(OUT / "designkit.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    main()

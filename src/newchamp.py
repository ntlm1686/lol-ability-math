"""Groundwork for predicting and designing new champions.

Usage: python newchamp.py <models_dir> <out_dir>        (run after model_similarity.py; writes out/newchamp.json)

Everything here is checked the way a new champion would test it: learn from kits that existed up to some year,
then look at the kits that came later.

  kit year      the year the current kit dates from: the release year, or the year of a full rework (hand-kept list)
  complexity    how much there is in a kit: effects, conditions, internal states, distinct player-visible features
  novelty       how close the closest earlier kit was when this kit came out
  completion    hide one ability, predict its features from the other four and the champion's class
  gaps          pairs of capabilities that are both common but almost never appear in the same kit
"""
import collections
import json
import math
import re
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import model_similarity as ms

warnings.filterwarnings("ignore")
MODELS, OUT = Path(sys.argv[1]), Path(sys.argv[2])

# Full reworks: the kit the models describe dates from this year, not from the champion's release.
# Kept by hand from memory of the patch history; it is certainly incomplete and smaller reworks are left out.
REWORK_YEAR = {
    "Karma": 2013, "MasterYi": 2013, "Heimerdinger": 2013, "Xerath": 2014, "Soraka": 2014, "Cassiopeia": 2014, "Viktor": 2014,
    "Sion": 2014, "Tristana": 2015, "Poppy": 2015, "Fiora": 2015, "Gangplank": 2015, "Taric": 2016, "Yorick": 2016, "Ryze": 2016,
    "Shen": 2016, "Katarina": 2016, "Talon": 2016, "Rengar": 2016, "Warwick": 2017, "Galio": 2017, "Urgot": 2017, "Evelynn": 2017,
    "Maokai": 2017, "Sejuani": 2017, "Swain": 2018, "Irelia": 2018, "Aatrox": 2018, "Akali": 2018, "Nunu": 2018, "Kayle": 2019,
    "Mordekaiser": 2019, "Pantheon": 2019, "Fiddlesticks": 2020, "Volibear": 2020, "DrMundo": 2021, "Udyr": 2022, "AurelionSol": 2023,
    "Skarner": 2024,
}
SLOTS = "PQWER"


def load():
    D = ms.compute(MODELS, OUT)
    AB = D["AB"]
    rel = {r["champion"]: int(str(r["release"])[:4]) for r in AB if r.get("release")}
    zh = {r["champion"]: r["champion_zh"] for r in AB}
    year = {c: REWORK_YEAR.get(c, rel.get(c)) for c in D["champs"]}
    return D, year, rel, zh


def complexity(D, year):
    """per champion: how much is in the kit, counted over the main forms of its five abilities"""
    out = {}
    for f in sorted(MODELS.glob("*.json")):
        m = json.load(open(f, encoding="utf-8"))
        ev = ef = cond = 0
        for k, ab in m["abilities"].items():
            for e in ab.get("events", []):
                ev += 1
                ef += len(e.get("do", []))
                cond += bool(e.get("if"))
        feats = {a for r in D["rows"] if r["champion"] == m["champion"] for a in r["atoms"] if ms.zh_atom(a) and not a.startswith("ult&")}
        out[m["champion"]] = {"effects": ef, "events": ev, "conditions": cond, "states": len(m.get("state", {})),
                              "forms": sum(len(k) > 1 for k in m["abilities"]), "features": len(feats)}
    return out


def novelty(D, year):
    """for each kit, the closest kit that already existed; and the same against 20 random earlier kits, so that
    a later kit is not "less novel" just because there are more earlier ones to resemble"""
    ch, KK = D["champs"], D["champ_kit"]
    rng = np.random.default_rng(0)
    out = {}
    for i, c in enumerate(ch):
        prev = [j for j, p in enumerate(ch) if year[p] < year[c]]
        if len(prev) < 20:
            continue
        j = max(prev, key=lambda j: KK[i, j])
        fixed = float(np.mean([KK[i, rng.choice(prev, 20, replace=False)].max() for _ in range(40)]))
        out[c] = {"closest": ch[j], "sim": round(float(KK[i, j]), 3), "sim_fixed": round(fixed, 3)}
    return out


def completion(D, year, split=2019):
    """Hide one ability; predict which player-visible features it has. Train on kits from before `split`, test on later ones.
    Three predictors, each a list of feature probabilities:
      slot      what abilities in that slot usually have (knows nothing about the champion)
      class     the same, among champions of the same primary class
      kit       class, averaged with what the same slot has on the 10 champions whose OTHER four abilities are most alike
    A per-feature logistic regression on the other four abilities was tried first and did worse than `slot`."""
    rows, ch, DD = D["rows"], D["champs"], D["DD"]
    vis = collections.Counter(a for r in rows if len(r["key"]) == 1 for a in r["atoms"] if ms.zh_atom(a) and not a.startswith(("ult&", "slot:")))
    feats = sorted(a for a, n in vis.items() if n >= 10)
    F = len(feats)
    classes = sorted({t for c in ch for t in DD[c]["tags"]})
    kit = {c: {r["key"]: r for r in rows if r["champion"] == c and len(r["key"]) == 1} for c in ch}
    V = {c: {s: np.array([float(a in kit[c][s]["atoms"]) for a in feats]) for s in SLOTS} for c in ch if set(kit[c]) == set(SLOTS)}
    cl = {c: np.array([float(t in DD[c]["tags"]) for t in classes] + [float(DD[c]["stats"]["attackrange"] < 300)]) for c in V}
    tr = [c for c in V if year[c] < split]
    te = [c for c in V if year[c] >= split]
    idf = np.log(len(tr) / (1 + np.array([np.clip(sum(V[c].values()), 0, 1) for c in tr]).sum(0))) + 1
    P = {"slot": [], "class": [], "kit": []}
    Y, who = [], []
    for s in SLOTS:
        prior = np.mean([V[c][s] for c in tr], 0)
        bag = lambda c: np.clip(sum(V[c][o] for o in SLOTS if o != s), 0, 1)
        w = np.concatenate([idf, np.full(len(classes) + 1, 1.5)])
        A = np.array([np.concatenate([bag(c), cl[c]]) for c in tr]) * w
        B = np.array([np.concatenate([bag(c), cl[c]]) for c in te]) * w
        A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-9
        B /= np.linalg.norm(B, axis=1, keepdims=True) + 1e-9
        S = B @ A.T
        Ytr = np.array([V[c][s] for c in tr])
        for i, c in enumerate(te):
            same = [d for d in tr if DD[d]["tags"][0] == DD[c]["tags"][0]]
            cp = (np.sum([V[d][s] for d in same], 0) + 5 * prior) / (len(same) + 5)
            nn = np.argsort(-S[i])[:10]
            wt = S[i, nn] ** 2
            kn = ((wt[:, None] * Ytr[nn]).sum(0) + 3 * wt.mean() * prior) / (wt.sum() + 3 * wt.mean())
            P["slot"].append(prior); P["class"].append(cp); P["kit"].append((kn + cp) / 2)
            Y.append(V[c][s]); who.append((c, s))
    Y = np.array(Y)
    P = {k: np.array(v) for k, v in P.items()}

    def ap(p, y):
        hits = np.nonzero(y[np.argsort(-p)])[0] + 1
        return float(np.mean([(k + 1) / h for k, h in enumerate(hits)])) if len(hits) else np.nan

    def scores(Pm, mask=None):
        idx = range(len(Y)) if mask is None else np.nonzero(mask)[0]
        return {"map": round(float(np.nanmean([ap(Pm[i], Y[i]) for i in idx])), 3),
                "p5": round(float(np.mean([Y[i][np.argsort(-Pm[i])[:5]].mean() for i in idx])), 3)}
    res = {"split": split, "train": len(tr), "test": len(te), "features": F, **{k: scores(v) for k, v in P.items()}, "slots": {}}
    for s in SLOTS:
        m = np.array([w_[1] == s for w_ in who])
        res["slots"][s] = {k: scores(v, m)["p5"] for k, v in P.items()}
    ex = []
    for c in sorted(te, key=lambda c: -year[c])[:6]:
        i = who.index((c, "R"))
        top = np.argsort(-P["kit"][i])[:6]
        ex.append({"champion": c, "year": year[c], "predicted": [[ms.zh_atom(feats[j]), bool(Y[i, j])] for j in top],
                   "missed": [ms.zh_atom(feats[j]) for j in np.nonzero(Y[i])[0] if j not in top][:6]})
    res["examples"] = ex
    return res


def gaps(D, year):
    """pairs of kit-level capabilities that are each common but rarely share a kit"""
    rows, ch = D["rows"], D["champs"]
    caps = {k: v for k, v in ms.PROFILE.items() if k not in ("form_switcher", "single_damage", "aoe_damage", "on_attack")}
    has = {c: {k for k, pat in caps.items() if any(re.search(pat, a) for r in rows if r["champion"] == c for a in r["atoms"])} for c in ch}
    DD = D["DD"]
    for c in ch:
        has[c].add("melee" if DD[c]["stats"]["attackrange"] < 300 else "ranged")
    names = sorted({k for v in has.values() for k in v})
    n = len(ch)
    cnt = {k: sum(k in has[c] for c in ch) for k in names}
    out = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if {a, b} == {"melee", "ranged"} or min(cnt[a], cnt[b]) < 15:
                continue
            both = [c for c in ch if a in has[c] and b in has[c]]
            exp = cnt[a] * cnt[b] / n
            out.append({"a": a, "b": b, "expected": round(exp, 1), "actual": len(both), "lift": round(len(both) / exp, 2),
                        "who": both[:6]})
    out.sort(key=lambda g: g["lift"])
    return {"rare": out[:14], "common": out[-8:][::-1], "counts": cnt}


LANES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "SUPPORT"]
CAPS = {k: v for k, v in ms.PROFILE.items() if k != "form_switcher"}


def next_mechanics(D, year, keep=30):
    """Which two features, never yet found in the same ability, will a future ability combine? Every pair of features
    (the finer ones the similarity uses, seen in at least six abilities) that no ability has together yet is a
    candidate. Score = sum of three ranks: how common each feature is, how often one champion already has them on two
    different abilities, how alike their usual partners are. Tested by hiding later kits: with 2016 or 2019 as the cut,
    the top hundred hold two to two and a half times as many later-made pairs as a random hundred (2016: 73 vs 37,
    2019: 43 vs 17). Most of that comes from the first rank alone (how common: 64 and 44); the other two add some in
    2016 and nothing in 2019. The three-rank sum was fixed before the test, not chosen on it."""
    import itertools
    from model_similarity import zh_atom
    rows = D["rows"]
    rk = lambda v: np.argsort(np.argsort(np.asarray(v, float)))

    def rank(abil):
        df = collections.Counter(a for _, _, s in abil for a in s)
        V = sorted(a for a, v in df.items() if v >= 6)
        ix = {a: i for i, a in enumerate(V)}
        S = [sorted(ix[a] for a in s if a in ix) for _, _, s in abil]
        seen = collections.Counter(p for s_ in S for p in itertools.combinations(s_, 2))
        kit, who = collections.Counter(), collections.defaultdict(list)
        by = collections.defaultdict(list)
        for (c, k, _), s_ in zip(abil, S):
            by[c].append((k, s_))
        for c, u in by.items():
            for (ka, a), (kb, b) in itertools.combinations(u, 2):
                for p in itertools.product(a, b):
                    if p[0] != p[1]:
                        q = tuple(sorted(p))
                        kit[q] += 1
                        who[q].append([c, ka, kb] if p[0] < p[1] else [c, kb, ka])
        n = len(V)
        co = np.zeros((n, n))
        for (a, b), v in seen.items():
            co[a, b] = co[b, a] = v
        nz = co / (np.linalg.norm(co, axis=1, keepdims=True) + 1e-9)
        tri = nz @ nz.T
        # an ability has one range band and one kind, so two of those can never meet
        excl = lambda a, b: a.split(":")[0] == b.split(":")[0] and a.split(":")[0] in ("range", "kind")
        cand = [p for p in itertools.combinations(range(n), 2) if seen[p] == 0 and not excl(V[p[0]], V[p[1]])]
        sc = rk([df[V[a]] * df[V[b]] for a, b in cand]) + rk([kit[p] for p in cand]) + rk([tri[a, b] for a, b in cand])
        pop = np.array([df[V[a]] * df[V[b]] for a, b in cand], float)
        return V, cand, sc, pop, who
    # raw features only: "ult&x" and "slot:" repeat the ultimate flag, "use:" is read off other features
    raw = lambda a: zh_atom(a) and "&" not in a and not a.startswith(("slot:", "use:"))
    ab = [(r["champion"], r["key"], {a for a in r["atoms"] if raw(a)}) for r in rows]
    tests = {}
    for split in (2016, 2019):
        old = [x for x in ab if year[x[0]] < split]
        new = [x for x in ab if year[x[0]] >= split]
        V, cand, sc, pop, _ = rank(old)
        newp = {p for _, _, s in new for p in itertools.combinations(sorted(s), 2)}
        y = np.array([tuple(sorted((V[a], V[b]))) in newp for a, b in cand])
        top, topp = np.argsort(-sc)[:100], np.argsort(-pop)[:100]
        tests[str(split)] = {"candidates": len(cand), "appeared": int(y.sum()), "top100": int(y[top].sum()),
                             "random100": round(float(100 * y.mean()), 1), "common100": int(y[topp].sum())}
    # A new ability for a pair: merge the most typical ability carrying each feature (atom vectors summed). Tested the
    # same way: for every pair first combined after the cut, merge two earlier abilities and compare with the real later
    # abilities that combine it; baseline = the better of the two donors alone (picked knowing the answer).
    Wm = D["W"]
    idx_r = {(r["champion"], r["key"]): i for i, r in enumerate(rows)}

    def donors(abil_ix, a, b):
        da = [i for i in abil_ix if a in ab[i][2]]
        db = [i for i in abil_ix if b in ab[i][2]]
        if not da or not db:
            return None
        ia = da[int(np.argmax(Wm[da] @ Wm[da].mean(0)))]
        ib = db[int(np.argmax(Wm[db] @ Wm[db].mean(0)))]
        return (ia, ib) if ia != ib else None
    merge_tests = {}
    for split in (2016, 2019):
        old = [i for i, x in enumerate(ab) if year[x[0]] < split]
        seen = {p for i in old for p in itertools.combinations(sorted(ab[i][2]), 2)}
        tgt = collections.defaultdict(list)
        for i, x in enumerate(ab):
            if year[x[0]] >= split:
                for p in itertools.combinations(sorted(x[2]), 2):
                    if p not in seen:
                        tgt[p].append(i)
        m_, o_ = [], []
        for (a, b), reals in tgt.items():
            d = donors(old, a, b)
            if d:
                v = Wm[d[0]] + Wm[d[1]]
                v = v / np.linalg.norm(v)
                R = Wm[reals]
                m_.append(float((R @ v).max()))
                o_.append(float(max((R @ Wm[d[0]]).max(), (R @ Wm[d[1]]).max())))
        m_, o_ = np.array(m_), np.array(o_)
        merge_tests[str(split)] = {"pairs": len(m_), "merged": round(float(m_.mean()), 3), "one_donor": round(float(o_.mean()), 3),
                                   "merged_wins": round(float((m_ > o_).mean()), 3)}
    V, cand, sc, pop, who = rank(ab)
    out = []
    for i in np.argsort(-sc)[:keep]:
        a, b = cand[i]
        ex = sorted(who.get((a, b), []), key=lambda w: -year[w[0]])[:3]
        d = donors(range(len(ab)), V[a], V[b])
        mix = [[ab[i][0], ab[i][1]] for i in d] if d else []
        out.append({"a": V[a], "b": V[b], "a_zh": zh_atom(V[a]), "b_zh": zh_atom(V[b]), "split_on": ex, "merge": mix})
    return {"tests": tests, "merge_tests": merge_tests, "list": out}


def brief_vector(c, DD, PINFO, classes):
    """what is known about a champion before its kit is designed: classes, melee or ranged, lanes, Riot's five ratings"""
    return ([float(t in DD[c]["tags"]) for t in classes] + [float(DD[c]["tags"][0] == t) for t in classes]
            + [float(DD[c]["stats"]["attackrange"] < 300)] + [float(l in PINFO[c]["positions"]) for l in LANES]
            + [x / 3 for x in PINFO[c]["ratings"]])


def design(D, year):
    """Everything the page's design desk needs, and how well each piece does on kits it has not seen.

    brief -> capabilities   one logistic regression per capability; tested on kits from 2016 / 2019 / 2022 on
    where it goes           how often each capability sits on each key, overall and per class (a norm, not a prediction:
                            on later kits the class-specific version is no better than "the usual key")
    numbers                 10 / 50 / 90 % of cooldown, damage and range per key (the features of an ability do not
                            predict its cooldown better than the key's own median, so the band is per key)
    precedents              the page finds the existing kits closest to a designed one; tested by designing each
                            2019+ kit from its own brief and capabilities and checking whether the precedents found
                            among earlier kits are the ones the overall similarity score calls most similar"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    rows, ch, DD = D["rows"], D["champs"], D["DD"]
    PINFO = D["play"][1]
    AB = {(r["champion"], r["slot"]): r for r in D["AB"]}
    classes = sorted({t for c in ch for t in DD[c]["tags"]})
    kit = {c: [r for r in rows if r["champion"] == c and len(r["key"]) == 1] for c in ch}
    slot_has = lambda c, pat: [r["key"] for r in kit[c] if any(re.search(pat, a) for a in r["atoms"])]
    Y = np.array([[float(bool(slot_has(c, p))) for p in CAPS.values()] for c in ch])
    X = np.array([brief_vector(c, DD, PINFO, classes) for c in ch])
    yr = np.array([year[c] for c in ch])
    names = list(CAPS)
    fit = lambda Xa, ya: LogisticRegression(C=0.5, max_iter=500).fit(Xa, ya)
    usable = lambda y: 3 < y.sum() < len(y) - 3

    tests = {}
    for split in (2016, 2019, 2022):
        tr, te = yr < split, yr >= split
        base = Y[tr].mean(0)
        P = np.array([fit(X[tr], Y[tr, j]).predict_proba(X[te])[:, 1] if usable(Y[tr, j]) else np.full(te.sum(), base[j])
                      for j in range(len(names))]).T
        B = np.tile(base, (te.sum(), 1))
        auc = {names[j]: round(float(roc_auc_score(Y[te, j], P[:, j])), 2) for j in range(len(names)) if 0 < Y[te, j].sum() < te.sum() and usable(Y[tr, j])}
        tests[str(split)] = {"train": int(tr.sum()), "test": int(te.sum()),
                             "acc_base": round(float(((B > 0.5) == Y[te]).mean()), 3), "acc": round(float(((P > 0.5) == Y[te]).mean()), 3),
                             "brier_base": round(float(((B - Y[te]) ** 2).mean()), 3), "brier": round(float(((P - Y[te]) ** 2).mean()), 3),
                             "auc_mean": round(float(np.mean(list(auc.values()))), 3), "auc": auc}
        if split == 2019:  # precedents: design each later kit from its brief and real capabilities, look only among earlier kits
            ALL = np.load(OUT / "model_sim.npz")["champ_all"]
            tri, tei = np.nonzero(tr)[0], np.nonzero(te)[0]
            hit, rand = [], []
            for i in tei:
                d = desk_distance(X[i], Y[i], X[tri], Y[tri])
                found = set(tri[np.argsort(d)[:5]])
                true = set(tri[np.argsort(-ALL[i, tri])[:5]])
                hit.append(len(found & true) / 5)
                rand.append(5 / len(tri))
            tests["precedents"] = {"overlap5": round(float(np.mean(hit)), 3), "chance": round(float(np.mean(rand)), 3), "n": len(tei)}
    # the live model: all kits
    coef, icpt = [], []
    for j in range(len(names)):
        if usable(Y[:, j]):
            m = fit(X, Y[:, j])
            coef.append([round(float(v), 3) for v in m.coef_[0]]); icpt.append(round(float(m.intercept_[0]), 3))
        else:
            p = Y[:, j].mean()
            coef.append([0.0] * X.shape[1]); icpt.append(round(float(math.log((p + 1e-3) / (1 - p + 1e-3))), 3))
    # where each capability usually sits
    where = {}
    for j, (k, pat) in enumerate(CAPS.items()):
        cnt = collections.Counter(s for c in ch for s in slot_has(c, pat))
        by = {t: collections.Counter(s for c in ch if DD[c]["tags"][0] == t for s in slot_has(c, pat)) for t in classes}
        ex = collections.defaultdict(list)
        for c in ch:
            for s_ in slot_has(c, pat):
                a = AB.get((c, s_))
                if a and len(ex[s_]) < 60:
                    ex[s_].append([c, a.get("name_zh") or s_, DD[c]["tags"][0]])
        where[k] = {"all": {s_: cnt.get(s_, 0) for s_ in SLOTS}, "class": {t: {s_: by[t].get(s_, 0) for s_ in SLOTS} for t in classes}, "examples": ex}
    # number bands per key (and per key within a class where there are enough abilities)
    def band(vals):
        vals = [v for v in vals if v is not None and v > 0]
        return [round(float(np.quantile(vals, q)), 1) for q in (0.1, 0.5, 0.9)] + [len(vals)] if len(vals) >= 8 else None
    numbers = {}
    for s_ in "QWER":
        recs = [(c, AB[(c, s_)]) for c in ch if (c, s_) in AB]
        g = lambda f, sel=None: band([f(a) for c, a in recs if sel is None or DD[c]["tags"][0] == sel])
        cd1 = lambda a: (a.get("cd") or [None])[0]
        cdm = lambda a: (a.get("cd") or [None])[-1]
        numbers[s_] = {"cd_first": g(cd1), "cd_last": g(cdm), "damage": g(lambda a: a.get("dmg_ref_max")), "range": g(lambda a: a.get("range") if (a.get("range") or 0) < 20000 else None),
                       "class": {t: {"cd_first": g(cd1, t), "cd_last": g(cdm, t), "damage": g(lambda a: a.get("dmg_ref_max"), t)} for t in classes}}
    # coverage of the 10-90 band on later kits (bands from earlier kits)
    cov = []
    for s_ in "QWER":
        old = [AB[(c, s_)]["cd"][0] for c in ch if year[c] < 2019 and (c, s_) in AB and AB[(c, s_)].get("cd") and AB[(c, s_)]["cd"][0]]
        new = [AB[(c, s_)]["cd"][0] for c in ch if year[c] >= 2019 and (c, s_) in AB and AB[(c, s_)].get("cd") and AB[(c, s_)]["cd"][0]]
        lo, hi = np.quantile(old, 0.1), np.quantile(old, 0.9)
        cov += [lo <= v <= hi for v in new]
    tests["cd_band_coverage"] = round(float(np.mean(cov)), 3)
    return {"caps": names, "classes": classes, "lanes": LANES, "coef": coef, "intercept": icpt, "tests": tests, "where": where,
            "numbers": numbers, "base": [round(float(v), 3) for v in Y.mean(0)],
            "champions": {c: {"x": [round(float(v), 2) for v in X[i]], "y": [int(v) for v in Y[i]], "year": year[c]} for i, c in enumerate(ch)}}


def predict_role(D, year):
    """A new kit arrives: what will it be? Class, lanes and Riot's five ratings predicted from the kit alone (how many
    abilities carry each capability, what its abilities and small combos do in the simulator, base stats), learned from
    kits that existed before a cut-off year and tested on the ones after. Baselines guess the most common answer."""
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import roc_auc_score
    rows, ch, DD, PI = D["rows"], D["champs"], D["DD"], D["play"][1]
    cp = json.load(open(OUT / "combo.json", encoding="utf-8"))["champions"]
    kit = {c: [r for r in rows if r["champion"] == c and len(r["key"]) == 1] for c in ch}

    def feats(c):
        st, v = DD[c]["stats"], cp[c]["v"]
        return ([sum(any(re.search(p_, a) for a in r["atoms"]) for r in kit[c]) for p_ in CAPS.values()] +
                [math.log1p(v["dmg6"]), v["area_dmg"], v["magic"], v["from_attacks"], math.sqrt(v["hard_cc"]), math.sqrt(v["soft_cc"]),
                 v["dashes"], min(v["reach"], 1500) / 1500, math.log1p(v["sustain"]), v["ally"]] +
                [min(st["attackrange"], 650) / 650, float(st["attackrange"] < 300), st["hp"] / 700, st["armor"] / 40, st["movespeed"] / 350,
                 st["attackdamage"] / 70, float(DD[c]["partype"] == "Mana")])
    X = np.array([feats(c) for c in ch])
    yr = np.array([year[c] for c in ch])
    classes = sorted({DD[c]["tags"][0] for c in ch})
    yc = np.array([classes.index(DD[c]["tags"][0]) for c in ch])
    yl = np.array([[float(l in PI[c]["positions"]) for l in LANES] for c in ch])
    yt = np.array([PI[c]["ratings"] for c in ch], float)
    lr = lambda: LogisticRegression(C=0.1, max_iter=3000)
    tests, held = {}, {}
    for split in (2016, 2019):
        tr, te = yr < split, yr >= split
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Z = (X - mu) / sd
        m = lr().fit(Z[tr], yc[tr])
        pc = m.predict_proba(Z[te])
        PL = np.array([lr().fit(Z[tr], yl[tr, j]).predict_proba(Z[te])[:, 1] for j in range(len(LANES))]).T
        # a rating of 0 means the source has none (Zeri's and Yunara's utility): left out of training and scoring
        R = np.zeros((int(te.sum()), yt.shape[1]))
        base_r = np.zeros(yt.shape[1])
        for j in range(yt.shape[1]):
            ok = tr & (yt[:, j] > 0)
            R[:, j] = np.clip(np.round(Ridge(alpha=10).fit(Z[ok], yt[ok, j]).predict(Z[te])), 1, 3)
            base_r[j] = np.round(yt[ok, j].mean())
        has = yt[te] > 0
        hit, bhit = (R == yt[te]) & has, (base_r == yt[te]) & has
        n = int(te.sum())
        tests[str(split)] = {
            "train": int(tr.sum()), "test": n,
            "class": round(float((m.classes_[pc.argmax(1)] == yc[te]).mean()), 3),
            "class_top2": round(float(np.mean([yc[te][i] in m.classes_[np.argsort(-pc[i])[:2]] for i in range(n)])), 3),
            "class_base": round(float((yc[te] == np.bincount(yc[tr]).argmax()).mean()), 3),
            "lane": round(float(np.mean([yl[te][i, PL[i].argmax()] == 1 for i in range(n)])), 3),
            "lane_base": round(float(np.mean([yl[te][i, yl[tr].sum(0).argmax()] == 1 for i in range(n)])), 3),
            "lane_auc": round(float(np.mean([roc_auc_score(yl[te, j], PL[:, j]) for j in range(len(LANES)) if 0 < yl[te, j].sum() < n])), 3),
            "rating": round(float(hit.sum() / has.sum()), 3), "rating_base": round(float(bhit.sum() / has.sum()), 3),
            "rating_each": [round(float(v), 2) for v in hit.sum(0) / has.sum(0)], "rating_each_base": [round(float(v), 2) for v in bhit.sum(0) / has.sum(0)]}
        if split == 2019:
            for k, c in enumerate(np.array(ch)[te]):
                held[str(c)] = {"year": year[c], "class": [[classes[m.classes_[i]], round(float(pc[k, i]), 2)] for i in np.argsort(-pc[k])[:2]],
                                "true_class": DD[c]["tags"][0], "lanes": [[LANES[j], round(float(PL[k, j]), 2)] for j in np.argsort(-PL[k])[:2]],
                                "true_lanes": [l for l in LANES if l in PI[c]["positions"]], "rating": [int(v) for v in R[k]], "true_rating": [int(v) for v in yt[te][k]]}
    return {"classes": classes, "lanes": LANES, "tests": tests, "held": held}


def desk_distance(x, y, X, Y):
    """how far a designed kit (brief x, capabilities y) is from existing ones: capabilities count double.
    The page computes the same thing in JavaScript."""
    return 2 * np.abs(Y - y).mean(1) + np.abs(X - x).mean(1)


if __name__ == "__main__":
    D, year, rel, zh = load()
    cx, nov = complexity(D, year), novelty(D, year)
    by_year = collections.defaultdict(list)
    for c in D["champs"]:
        by_year[year[c]].append(c)
    era = lambda y: "2009–2011" if y <= 2011 else "2012–2014" if y <= 2014 else "2015–2017" if y <= 2017 else "2018–2020" if y <= 2020 else "2021–2025"
    eras = collections.defaultdict(list)
    for c in D["champs"]:
        eras[era(year[c])].append(c)
    trend = {e: {"n": len(cs), **{k: round(float(np.mean([cx[c][k] for c in cs])), 1) for k in ("effects", "conditions", "states", "features")},
                 "novel": round(float(np.mean([1 - nov[c]["sim_fixed"] for c in cs if c in nov] or [0])), 3)} for e, cs in sorted(eras.items())}
    comp = {str(s): completion(D, year, s) for s in (2016, 2019, 2022)}
    des = design(D, year)
    role = predict_role(D, year)
    for k_, t_ in role["tests"].items():
        print("从技能组预测", k_, t_)
    nm = next_mechanics(D, year)
    print("新机制组合回测", nm["tests"], "合成技能回测", nm["merge_tests"])
    res = {"next": nm, "role": role, "design": des, "zh": zh, "year": year, "complexity": cx, "novelty": nov, "trend": trend, "completion": comp, "gaps": gaps(D, year),
           "reworks": len(REWORK_YEAR)}
    json.dump(res, open(OUT / "newchamp.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("按年代：", json.dumps(trend, ensure_ascii=False))
    top = sorted(cx, key=lambda c: -cx[c]["effects"])
    print("最复杂：", [(zh[c], year[c], cx[c]["effects"]) for c in top[:12]])
    print("最简单：", [(zh[c], year[c], cx[c]["effects"]) for c in top[-10:]])
    for s_, r in comp.items():
        print(f"补全 {s_} 起为测试：训练 {r['train']} 测试 {r['test']} 特征 {r['features']} | 技能位 {r['slot']} 定位 {r['class']} 技能组 {r['kit']} | {r['slots']}")
    for e in comp["2019"]["examples"]:
        print(" ", zh[e["champion"]], "R 预测:", e["predicted"], "漏:", e["missed"])
    for k, t in des["tests"].items():
        print("设计台检验", k, {a: b for a, b in t.items() if a != "auc"} if isinstance(t, dict) else t)
    print("各能力 AUC（2019 起）：", sorted(des["tests"]["2019"]["auc"].items(), key=lambda t: -t[1]))
    print("数值区间 Q:", des["numbers"]["Q"]["cd_first"], des["numbers"]["Q"]["damage"], "R:", des["numbers"]["R"]["cd_first"], des["numbers"]["R"]["damage"])
    g = res["gaps"]
    print("少见组合：", [(x["a"], x["b"], x["expected"], x["actual"], x["who"][:3]) for x in g["rare"]])
    print("常见组合：", [(x["a"], x["b"], x["lift"]) for x in g["common"]])

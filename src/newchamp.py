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
    res = {"zh": zh, "year": year, "complexity": cx, "novelty": nov, "trend": trend, "completion": comp, "gaps": gaps(D, year),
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
    g = res["gaps"]
    print("少见组合：", [(x["a"], x["b"], x["expected"], x["actual"], x["who"][:3]) for x in g["rare"]])
    print("常见组合：", [(x["a"], x["b"], x["lift"]) for x in g["common"]])

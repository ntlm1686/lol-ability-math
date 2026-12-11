"""Statistics + prediction models over out/abilities.json.

Usage: python analyze.py <out_dir>
Writes stats.json (everything the report page needs).
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

OUT = Path(sys.argv[1])
D = json.load(open(OUT / "abilities.json", encoding="utf-8"))
A = D["abilities"]
SLOTS = ["P", "Q", "W", "E", "R"]
CLASSES = ["Fighter", "Tank", "Mage", "Assassin", "Marksman", "Support"]
CATS = ["control", "aoe_damage", "single_damage", "empowered_attack", "mobility", "sustain", "defense", "buff",
        "summon", "utility"]
TAGS = sorted({t for r in A for t in r["tags"]})
S = {}


def q(v, p):
    return round(float(np.percentile(v, p)), 2)


# ---- 1. category x slot, tags x slot ----
S["cat_by_slot"] = {c: [sum(1 for r in A if r["slot"] == s and r["category"] == c) for s in SLOTS] for c in CATS}
n_slot = {s: sum(1 for r in A if r["slot"] == s) for s in SLOTS}
S["tag_by_slot"] = {t: [round(100 * sum(1 for r in A if r["slot"] == s and t in r["tags"]) / n_slot[s], 1)
                        for s in SLOTS] for t in TAGS}
S["tag_total"] = {t: sum(1 for r in A if t in r["tags"]) for t in TAGS}
S["targeting_by_slot"] = {}
for r in A:
    if r["labelled"]:
        S["targeting_by_slot"].setdefault(r["targeting"], [0] * 5)[SLOTS.index(r["slot"])] += 1

# ---- 2. cooldowns ----
cd = {}
for s in SLOTS[1:]:
    rows = [r["cd"] for r in A if r["slot"] == s and r["cd"] and r["cd"][0] > 0]
    n_rank = 3 if s == "R" else 5
    rows = [c for c in rows if len(c) >= n_rank]
    arr = np.array([c[:n_rank] for c in rows])
    cd[s] = {"n": len(rows), "mean": [round(float(x), 2) for x in arr.mean(0)],
             "p25": [q(arr[:, i], 25) for i in range(n_rank)], "p50": [q(arr[:, i], 50) for i in range(n_rank)],
             "p75": [q(arr[:, i], 75) for i in range(n_rank)],
             "flat_share": round(100 * float((arr[:, 0] == arr[:, -1]).mean()), 1),
             "rank1": [float(x) for x in arr[:, 0]]}
S["cd"] = cd
basic = [r for r in A if r["slot"] in "QWE" and r["cd"] and r["cd"][0] > 0]
S["cd_by_cat"] = {c: {"n": len(v), "p25": q(v, 25), "p50": q(v, 50), "p75": q(v, 75)}
                  for c in CATS for v in [[r["cd"][0] for r in basic if r["category"] == c]] if len(v) >= 5}
S["cd_by_tag"] = {t: {"n": len(v), "p50": q(v, 50)}
                  for t in TAGS for v in [[r["cd"][0] for r in basic if t in r["tags"]]] if len(v) >= 10}
S["cd_extremes"] = {
    "longest_basic": [[r["champion_zh"], r["slot"], r["name_zh"], r["cd"][0]] for r in
                      sorted(basic, key=lambda r: -r["cd"][0])[:8]],
    "shortest_basic": [[r["champion_zh"], r["slot"], r["name_zh"], r["cd"][0]] for r in
                       sorted(basic, key=lambda r: r["cd"][0])[:8]],
}

# ---- 3. damage formulas ----
dm = [r for r in A if r["dmg"]]
pts = []
for r in dm:
    f = r["dmg"]
    pts.append({"c": r["champion_zh"], "s": r["slot"], "n": r["name_zh"],
                "base": f.get("base", [0])[-1], "ap": round(f.get("AP", [0])[-1], 3),
                "ad": round(f.get("AD", [0])[-1] + f.get("bAD", [0])[-1], 3),
                "ref": r["dmg_ref_max"], "cd": r["cd"][-1] if r["cd"] else None})
S["dmg_points"] = pts
S["dmg_scaling"] = {
    "n": len(dm),
    "AP": sum(1 for r in dm if "AP" in r["dmg"]), "AD": sum(1 for r in dm if "AD" in r["dmg"] or "bAD" in r["dmg"]),
    "both": sum(1 for r in dm if "AP" in r["dmg"] and ("AD" in r["dmg"] or "bAD" in r["dmg"])),
    "health": sum(1 for r in dm if any(k in r["dmg"] for k in ("tMaxHP", "tMissHP", "tCurHP", "HP", "bHP"))),
    "ap_ratio_p50": q([r["dmg"]["AP"][-1] for r in dm if "AP" in r["dmg"]], 50),
    "bad_ratio_p50": q([r["dmg"]["bAD"][-1] for r in dm if "bAD" in r["dmg"]], 50),
    "ad_ratio_p50": q([r["dmg"]["AD"][-1] for r in dm if "AD" in r["dmg"]], 50),
}
S["dmg_ref_by_slot"] = {s: {"n": len(v), "p25": q(v, 25), "p50": q(v, 50), "p75": q(v, 75)}
                        for s in SLOTS for v in [[r["dmg_ref_max"] for r in dm if r["slot"] == s]] if len(v) >= 5}

# ---- 4. by champion class, by release year ----
S["tag_by_class"] = {}
for c in CLASSES:
    rows = [r for r in A if c in r["classes"]]
    S["tag_by_class"][c] = {"n": len(rows), **{t: round(100 * sum(1 for r in rows if t in r["tags"]) / len(rows), 1)
                                              for t in TAGS}}
by_year = collections.defaultdict(list)
for r in A:
    if r["release"]:
        y = int(r["release"][:4])
        era = "2009–2010" if y <= 2010 else "2011–2013" if y <= 2013 else "2014–2017" if y <= 2017 else \
            "2018–2021" if y <= 2021 else "2022–2025"
        by_year[era].append(r)
S["by_era"] = {e: {"champions": len({r["champion"] for r in v}),
                   "tags_per_ability": round(float(np.mean([len(r["tags"]) for r in v])), 2),
                   "words_per_ability": round(float(np.mean([len(r["text"].split()) for r in v])), 1),
                   "dash_pct": round(100 * float(np.mean(["dash" in r["tags"] or "blink" in r["tags"] for r in v])), 1),
                   "recast_pct": round(100 * float(np.mean(["recast" in r["tags"] for r in v])), 1)}
               for e, v in sorted(by_year.items())}

# ---- 5. tag co-occurrence (lift) ----
T = np.array([[t in r["tags"] for t in TAGS] for r in A], dtype=float)
p = T.mean(0)
pairs = []
for i in range(len(TAGS)):
    for j in range(i + 1, len(TAGS)):
        n = int((T[:, i] * T[:, j]).sum())
        if n >= 12 and not {TAGS[i], TAGS[j]} <= {"damage", "aoe", "dot", "true_damage", "pct_health_damage", "execute"}:
            pairs.append([TAGS[i], TAGS[j], n, round(n / len(A) / (p[i] * p[j]), 2)])
S["cooccur_top"] = sorted(pairs, key=lambda x: -x[3])[:12]
S["cooccur_bottom"] = sorted(pairs, key=lambda x: x[3])[:8]

# ---- 6. unsupervised archetypes ----
km = KMeans(n_clusters=8, n_init=20, random_state=0).fit(T)
clusters = []
for k in range(8):
    idx = np.where(km.labels_ == k)[0]
    centre = km.cluster_centers_[k]
    top = [[TAGS[i], round(float(centre[i]) * 100)] for i in np.argsort(-centre)[:4] if centre[i] > 0.25]
    dist = np.linalg.norm(T[idx] - centre, axis=1)
    ex = [f'{A[i]["champion_zh"]} {A[i]["slot"]}' for i in idx[np.argsort(dist)[:4]]]
    slots = collections.Counter(A[i]["slot"] for i in idx)
    clusters.append({"n": int(len(idx)), "top": top, "examples": ex, "slots": [slots.get(s, 0) for s in SLOTS]})
S["clusters"] = sorted(clusters, key=lambda c: -c["n"])

# ---- 7. prediction ----
L = [r for r in A if r["labelled"]]
NEW = [r for r in A if not r["labelled"]]


def numeric(rows):
    X = []
    for r in rows:
        c = r["cd"] or [0]
        cost = r["cost"] or [0]
        rng = min(r["range"] or 0, 3000)
        X.append([float(r["slot"] == s) for s in SLOTS] + [float(k in r["classes"]) for k in CLASSES] +
                 [c[0], c[-1], c[0] - c[-1], cost[0], cost[-1], float(cost[0] == 0), rng,
                  float((r["range"] or 0) >= 20000)])
    return np.array(X)


def fit_predict(kind, tr, te):
    """returns class-probability matrix for te and the class order"""
    y = [r["category"] for r in tr]
    if kind == "numbers":
        m = RandomForestClassifier(400, min_samples_leaf=2, random_state=0, class_weight="balanced").fit(numeric(tr), y)
        return m.predict_proba(numeric(te)), list(m.classes_)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")
    Xtr = vec.fit_transform(r["text"] for r in tr)
    Xte = vec.transform(r["text"] for r in te)
    if kind == "text+numbers":
        mu, sd = numeric(tr).mean(0), numeric(tr).std(0) + 1e-9
        Xtr = hstack([Xtr, csr_matrix((numeric(tr) - mu) / sd * 0.3)]).tocsr()
        Xte = hstack([Xte, csr_matrix((numeric(te) - mu) / sd * 0.3)]).tocsr()
    m = LogisticRegression(C=10, max_iter=3000, class_weight="balanced").fit(Xtr, y)
    return m.predict_proba(Xte), list(m.classes_)


def baseline(tr, te):
    best = {s: collections.Counter(r["category"] for r in tr if r["slot"] == s).most_common(1)[0][0] for s in SLOTS}
    return float(np.mean([best[r["slot"]] == r["category"] for r in te]))


def score(kind, tr, te):
    P, cl = fit_predict(kind, tr, te)
    y = [r["category"] for r in te]
    top1 = [cl[i] for i in P.argmax(1)]
    top3 = [[cl[j] for j in np.argsort(-row)[:3]] for row in P]
    return (float(np.mean([a == b for a, b in zip(top1, y)])),
            float(np.mean([b in a for a, b in zip(top3, y)])), f1_score(y, top1, average="macro"), top1)


groups = [r["champion"] for r in L]
res = {}
for kind in ["numbers", "text", "text+numbers"]:
    acc, acc3, f1, base = [], [], [], []
    for tr_i, te_i in GroupKFold(5).split(L, groups=groups):
        tr, te = [L[i] for i in tr_i], [L[i] for i in te_i]
        a, a3, f, _ = score(kind, tr, te)
        acc.append(a); acc3.append(a3); f1.append(f); base.append(baseline(tr, te))
    res[kind] = {"acc": round(100 * np.mean(acc), 1), "top3": round(100 * np.mean(acc3), 1),
                 "macro_f1": round(100 * np.mean(f1), 1), "acc_sd": round(100 * np.std(acc), 1)}
    res["baseline"] = {"acc": round(100 * np.mean(base), 1)}
S["cv"] = res

# time split: learn from champions released before 2020, predict the ones released since
old = [r for r in L if r["release"] and r["release"] < "2020"]
new = [r for r in L if r["release"] and r["release"] >= "2020"]
ts = {"train_champions": len({r["champion"] for r in old}), "test_champions": len({r["champion"] for r in new}),
      "baseline": round(100 * baseline(old, new), 1)}
confusion = None
for kind in ["numbers", "text", "text+numbers"]:
    a, a3, f, top1 = score(kind, old, new)
    ts[kind] = {"acc": round(100 * a, 1), "top3": round(100 * a3, 1), "macro_f1": round(100 * f, 1)}
    if kind == "text+numbers":
        confusion = [[sum(1 for r, p_ in zip(new, top1) if r["category"] == a_ and p_ == b_) for b_ in CATS]
                     for a_ in CATS]
S["time_split"] = ts
S["confusion"] = confusion

# per-tag text model (multi-label), cross-validated
tag_scores = {}
for t in TAGS:
    yall = np.array([t in r["tags"] for r in L])
    if yall.sum() < 20:
        continue
    pred = np.zeros(len(L), bool)
    for tr_i, te_i in GroupKFold(5).split(L, groups=groups):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")
        Xtr = vec.fit_transform(L[i]["text"] for i in tr_i)
        m = LogisticRegression(C=10, max_iter=3000, class_weight="balanced").fit(Xtr, yall[tr_i])
        pred[te_i] = m.predict(vec.transform(L[i]["text"] for i in te_i))
    tag_scores[t] = {"n": int(yall.sum()), "f1": round(100 * f1_score(yall, pred), 1)}
S["tag_f1"] = tag_scores

# the genuinely new champions (no wiki data at all)
preds = []
for kind in ["numbers", "text+numbers"]:
    P, cl = fit_predict(kind, L, NEW)
    for r, row in zip(NEW, P):
        key = (r["champion"], r["slot"])
        e = next((x for x in preds if x["key"] == key), None)
        if not e:
            e = {"key": key, "champion_zh": r["champion_zh"], "slot": r["slot"], "name_zh": r["name_zh"],
                 "rule_category": r["category"], "rule_tags": r["tags"], "cd": r["cd"]}
            preds.append(e)
        e[kind] = [[cl[j], round(float(row[j]) * 100)] for j in np.argsort(-row)[:3]]
for e in preds:
    e["key"] = "/".join(e["key"])
S["new_champions"] = preds
S["counts"] = {"champions": len({r["champion"] for r in A}), "abilities": len(A), "labelled": len(L),
               "with_formula": len(dm)}
json.dump(S, open(OUT / "stats.json", "w", encoding="utf-8"), ensure_ascii=False)

show = {k: S[k] for k in ["counts", "cat_by_slot", "cd_by_cat", "dmg_scaling", "dmg_ref_by_slot", "by_era", "cv",
                          "time_split", "tag_f1", "cooccur_top", "cooccur_bottom", "cd_extremes", "clusters",
                          "new_champions"]}
print({s: {k: v for k, v in cd[s].items() if k != "rank1"} for s in cd})
print(json.dumps(show, ensure_ascii=False, indent=None)[:9000])

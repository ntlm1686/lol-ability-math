"""Champion-to-champion similarity and the size of the champion design space.

Usage: python similarity.py <out_dir>

Ability similarity  s(a,b) = IDF-weighted cosine over tags (+ targeting, damage type as extra one-hot features)
Kit similarity      S(A,B) = best one-to-one matching of A's five abilities onto B's five (Hungarian), mean s
                    -> a dash on E in one kit can match a dash on Q in the other; passives only match passives.
Space size          entropy of the tag vector: independent model, and a Chow-Liu tree that removes pairwise redundancy.
"""
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import minimum_spanning_tree

OUT = Path(sys.argv[1])
D = json.load(open(OUT / "abilities.json", encoding="utf-8"))
A, REF = D["abilities"], D["ref_stats"]
SLOTS = ["P", "Q", "W", "E", "R"]
TAGS = sorted({t for r in A for t in r["tags"]})
TGT = sorted({r["targeting"] for r in A})
DMG = sorted({r["damage_type"] for r in A})
feats = TAGS + ["tgt:" + t for t in TGT] + ["dmg:" + d for d in DMG]
X = np.array([[t in r["tags"] for t in TAGS] + [r["targeting"] == t for t in TGT] +
              [r["damage_type"] == d for d in DMG] for r in A], dtype=float)
T = X[:, :len(TAGS)]
N = len(A)
idf = np.log(N / (X.sum(0) + 1))
idf[len(TAGS):] *= 0.5  # targeting / damage type count half as much as a tag
W = X * idf
W /= np.linalg.norm(W, axis=1, keepdims=True) + 1e-12
TAGSIM = W @ W.T


def shares(r):
    """how much of the reference damage comes from AP / AD / health scaling, and its size (all 0..1)"""
    f = r["dmg"]
    if not f:
        return [0, 0, 0, 0]
    part = {k: v[-1] * (1 if k == "base" else REF[k]) for k, v in f.items()}
    tot = sum(part.values()) or 1
    ap = part.get("AP", 0) / tot
    ad = (part.get("AD", 0) + part.get("bAD", 0)) / tot
    hp = sum(part.get(k, 0) for k in ("tMaxHP", "tMissHP", "tCurHP", "HP", "bHP")) / tot
    return [ap, ad, hp, min(tot, 1000) / 1000]


def numeric(r):
    cd = r["cd"][0] if r["cd"] else 0
    rng = r["range"] or 0
    rng = 0 if rng >= 20000 else min(rng, 2500)  # 25000 is the game's code for self / global casts
    return [math.log1p(cd) / math.log1p(200), rng / 2500] + shares(r)


NUM = np.array([numeric(r) for r in A])
NUMSIM = 1 - np.abs(NUM[:, None, :] - NUM[None, :, :]).mean(2)
NUMSIM = (NUMSIM - NUMSIM.mean()) / (1 - NUMSIM.mean())  # 0 = as alike as two random abilities, 1 = identical
W_NUM = 0.3
SIM = (1 - W_NUM) * TAGSIM + W_NUM * np.clip(NUMSIM, 0, 1)

champs = sorted({r["champion"] for r in A})
zh = {r["champion"]: r["champion_zh"] for r in A}
idx = {c: [next(i for i, r in enumerate(A) if r["champion"] == c and r["slot"] == s) for s in SLOTS] for c in champs}
info = {c: A[idx[c][0]] for c in champs}
prof = {c: NUM[idx[c]][:, 2:5].mean(0) for c in champs}  # the kit's AP / AD / health damage profile


def champ_sim(a, b):
    """champion-level traits: melee vs ranged, attack range, class, damage profile"""
    ra, rb = info[a]["attack_range"], info[b]["attack_range"]
    melee = float((ra < 300) == (rb < 300))
    rng = 1 - min(abs(ra - rb), 400) / 400
    ca, cb = set(info[a]["classes"]), set(info[b]["classes"])
    cls = len(ca & cb) / len(ca | cb)
    dmg = 1 - float(np.abs(prof[a] - prof[b]).sum()) / 2
    return 0.3 * melee + 0.15 * rng + 0.3 * cls + 0.25 * max(dmg, 0)


W_CHAMP = 0.25


def kit_sim(a, b):
    ia, ib = idx[a], idx[b]
    M = SIM[np.ix_(ia[1:], ib[1:])]
    r, c = linear_sum_assignment(-M)
    kit = (SIM[ia[0], ib[0]] + M[r, c].sum()) / 5
    return (1 - W_CHAMP) * kit + W_CHAMP * champ_sim(a, b), \
        [(SLOTS[i + 1], SLOTS[j + 1], float(M[i, j])) for i, j in zip(r, c)]


# ---------- ability-to-ability neighbours ----------
ab_nn = {}
for i, r in enumerate(A):
    row = SIM[i].copy()
    row[[j for j, o in enumerate(A) if o["champion"] == r["champion"]]] = -1  # skip the champion's own kit
    ab_nn[f'{r["champion"]}/{r["slot"]}'] = {
        "zh": f'{r["champion_zh"]} {r["slot"]} {r["name_zh"]}',
        "nn": [[f'{A[j]["champion_zh"]} {A[j]["slot"]} {A[j]["name_zh"]}', round(float(row[j]), 2)]
               for j in np.argsort(-row)[:6]]}
json.dump(ab_nn, open(OUT / "ability_neighbours.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
for k in ("Zed/R", "Darius/Q", "Darius/E", "Ahri/E", "Blitzcrank/Q", "Yasuo/W", "Zed/W"):
    print(ab_nn[k]["zh"], "->", "; ".join(f"{a} {b}" for a, b in ab_nn[k]["nn"][:5]))

n = len(champs)
K = np.eye(n)
for i in range(n):
    for j in range(i + 1, n):
        K[i, j] = K[j, i] = kit_sim(champs[i], champs[j])[0]
off = K - np.eye(n)
res = {"feature_count": len(feats)}
res["mean_sim"] = round(float(off.sum() / (n * (n - 1))), 3)
pairs = sorted(((K[i, j], champs[i], champs[j]) for i in range(n) for j in range(i + 1, n)), reverse=True)
res["top_pairs"] = [[zh[a], zh[b], round(float(s), 2)] for s, a, b in pairs[:15]]
res["bottom_pairs"] = [[zh[a], zh[b], round(float(s), 2)] for s, a, b in pairs[-5:]]
nn = off.max(1)
order = np.argsort(nn)
res["most_unique"] = [[zh[champs[i]], zh[champs[int(off[i].argmax())]], round(float(nn[i]), 2)] for i in order[:10]]
res["least_unique"] = [[zh[champs[i]], zh[champs[int(off[i].argmax())]], round(float(nn[i]), 2)] for i in order[::-1][:10]]
res["nn_quantiles"] = [round(float(np.percentile(nn, p)), 2) for p in (10, 50, 90)]
res["neighbours"] = {}
for c in ["Darius", "Ahri", "Yasuo", "LeeSin", "Jinx", "Thresh", "Garen", "Zed", "Lux", "Locke", "Zaahen"]:
    i = champs.index(c)
    res["neighbours"][zh[c]] = [[zh[champs[j]], round(float(off[i, j]), 2)] for j in np.argsort(-off[i])[:5]]
s, m = kit_sim("Darius", "Garen")
res["darius_garen"] = {"sim": round(float(s), 2), "matching": [[a, b, round(v, 2)] for a, b, v in m]}

# ---------- size of the space ----------
def h2(p):
    return 0.0 if p <= 0 or p >= 1 else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def tag_entropy(M):
    """(independent bits, Chow-Liu tree bits) of a binary matrix"""
    p = M.mean(0)
    hi = sum(h2(x) for x in p)
    d = M.shape[1]
    MI = np.zeros((d, d))
    for i in range(d):
        for j in range(i + 1, d):
            mi = 0.0
            for a in (0, 1):
                for b in (0, 1):
                    pij = ((M[:, i] == a) & (M[:, j] == b)).mean()
                    pa, pb = (M[:, i] == a).mean(), (M[:, j] == b).mean()
                    if pij > 0:
                        mi += pij * math.log2(pij / (pa * pb))
            # small-sample bias correction for a 2x2 table
            MI[i, j] = max(mi - 1 / (2 * M.shape[0] * math.log(2)), 0)
    tree = -minimum_spanning_tree(-MI).toarray()
    return hi, hi - tree.sum()


sets = collections.Counter(frozenset(r["tags"]) for r in A)
n1 = sum(1 for v in sets.values() if v == 1)
hi, ht = tag_entropy(T)
space = {
    "tags": len(TAGS), "raw_tag_sets": f"2^{len(TAGS)} = {2 ** len(TAGS):.2e}",
    "observed_distinct_tag_sets": len(sets), "singletons": n1,
    "good_turing_new_tagset_prob": round(n1 / N, 3),
    "most_common_tag_sets": [[sorted(k), v] for k, v in sets.most_common(6)],
    "mean_tags_per_ability": round(float(T.sum(1).mean()), 2),
    "bits_independent": round(hi, 1), "bits_tree": round(ht, 1),
    "effective_abilities_tree": f"{2 ** ht:.2e}",
}
per_slot = {}
tot_i = tot_t = 0
for s in SLOTS:
    M = T[[i for i, r in enumerate(A) if r["slot"] == s]]
    M = M[:, M.sum(0) > 0]
    a, b = tag_entropy(M)
    per_slot[s] = [round(a, 1), round(b, 1)]
    tot_i += a; tot_t += b
space["bits_per_slot_indep_tree"] = per_slot
space["kit_bits_independent"] = round(tot_i, 1)
space["kit_bits_tree"] = round(tot_t, 1)
space["effective_kits_tree"] = f"{2 ** tot_t:.2e}"
space["raw_kits"] = f"2^{5 * len(TAGS)} = {2.0 ** (5 * len(TAGS)):.2e}"
# how often does a whole-kit tag profile repeat / how many kits share a category 5-tuple
cat5 = collections.Counter(tuple(A[i]["category"] for i in idx[c]) for c in champs)
space["distinct_category_5tuples"] = len(cat5)
space["repeated_category_5tuples"] = [[list(k), v] for k, v in cat5.items() if v > 1]
bag = collections.Counter(tuple(sorted(A[i]["category"] for i in idx[c][1:])) for c in champs)
space["distinct_category_multisets_QWER"] = len(bag)
space["possible_category_multisets_QWER"] = math.comb(10 + 4 - 1, 4)
space["top_category_multisets"] = [[list(k), v] for k, v in bag.most_common(5)]
res["space"] = space
site = {}
for i, c in enumerate(champs):
    nb = []
    for j in np.argsort(-off[i])[:8]:
        o = champs[int(j)]
        _, m = kit_sim(c, o)
        nb.append({"id": o, "zh": zh[o], "sim": round(float(off[i, j]), 2),
                   "match": [[a, A[idx[c][SLOTS.index(a)]]["name_zh"], b, A[idx[o][SLOTS.index(b)]]["name_zh"],
                              round(v, 2)] for a, b, v in m]})
    site[c] = {"zh": zh[c], "title": info[c]["title_zh"], "nn": nb}
res["weights"] = {"numeric_in_ability": W_NUM, "champion_traits_in_kit": W_CHAMP}
json.dump({"champions": site, "summary": {k: res[k] for k in ("mean_sim", "top_pairs", "most_unique", "space", "weights")}},
          open(OUT / "similar_site.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
json.dump(res, open(OUT / "similarity.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
np.save(OUT / "kit_similarity.npy", K)


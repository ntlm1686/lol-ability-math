"""Ability and champion similarity computed from the ability models (models/*.json).

Usage: python model_similarity.py <models_dir> <out_dir>

Each ability becomes a bag of structural features read off its events:
  effect atoms   "cc:stun", "move:pull", "status:untargetable", "damage:magic", "buff:AS", ...
  who it hits    "cc:stun@single" vs "cc:stun@area" vs "@self"
  triggers       "on:recast", "on:attack_hit", "on:tick", ...
  state kinds    "state:stack", "state:mark", ...
  cast shape     "cast:direction", "kind:toggle", "charges"
plus a small numeric part (cooldown, range, cast time, cc duration).
Ability similarity = IDF-weighted cosine on the atoms (80%) + numeric closeness (20%).
Champion similarity = passive vs passive + best one-to-one matching of the remaining abilities (Hungarian).
"""
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

MODELS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
DD = json.load(open(MODELS.parent / "data" / "raw" / "ddragon_en.json", encoding="utf-8"))["data"]
ZH = {r["champion"]: r["champion_zh"] for r in json.load(open(OUT / "abilities.json", encoding="utf-8"))["abilities"]}
NAMEZH = {(r["champion"], r["slot"]): r["name_zh"] for r in
          json.load(open(OUT / "abilities.json", encoding="utf-8"))["abilities"]}

SINGLE = {"target", "first_hit", "ally", "first_enemy", "first_champion"}
SELF = {"self"}


def scope(sel):
    s = str(sel or "").lower()
    if s in SELF or s.startswith("self"):
        return "self"
    if s in SINGLE or "first" in s or s.startswith("target"):
        return "single"
    if "all" in s and "champion" in s:
        return "global"
    return "area"


def first_number(v):
    if isinstance(v, (int, float)):
        return float(v)
    try:
        import re
        m = re.search(r"-?\d+(\.\d+)?", str(v))
        return float(m.group()) if m else None
    except Exception:
        return None


def atoms_and_numbers(ab):
    A = collections.Counter()
    c = ab.get("cast", {})
    A[f"kind:{ab.get('kind', 'active')}"] += 1
    if c:
        A[f"cast:{c.get('targeting', 'none')}"] += 1
        if c.get("charges"):
            A["charges"] += 1
    if ab.get("mimicked_by"):
        A["mimicked"] += 1
    cc_dur, dmg_n = 0.0, 0
    for ev in ab.get("events", []):
        w = ev.get("when")
        if w not in ("cast", "hit", "after"):
            A[f"on:{w}"] += 1
        if ev.get("if"):
            A["conditional"] += 0.5
        for ef in ev.get("do", []):
            t = ef.get("type")
            if t == "damage":
                A[f"damage:{ef.get('dtype')}"] += 1
                A[f"damage@{scope(ef.get('to'))}"] += 1
                amt = str(ef.get("amount", ""))
                if "t_max_hp" in amt or "t_cur_hp" in amt:
                    A["damage:pct_hp"] += 1
                if "t_missing_hp" in amt:
                    A["damage:execute"] += 1
                if "AP" in amt.replace("t_AP", ""):
                    A["scale:AP"] += 1
                if "AD" in amt.replace("t_AD", ""):
                    A["scale:AD"] += 1
                if any(k in amt for k in ("HP", "hp", "armor", "MR")) and "t_" not in amt:
                    A["scale:tank"] += 1
                dmg_n += 1
            elif t == "cc":
                k = ef.get("kind")
                A[f"cc:{k}"] += 2  # crowd control defines an ability more than most things
                A[f"cc:{k}@{scope(ef.get('to'))}"] += 1
                d = first_number(ef.get("duration"))
                if d and k != "slow":
                    cc_dur = max(cc_dur, d)
            elif t == "move":
                k = ef.get("kind")
                who = scope(ef.get("who"))
                A[f"move:{k}@{'self' if who == 'self' else 'other'}"] += 2
            elif t in ("status", "buff"):
                k = ef.get("kind") if t == "status" else ef.get("stat")
                A[f"{t}:{k}"] += 1
                A[f"{t}@{scope(ef.get('to'))}"] += 0.5
            elif t in ("heal", "shield"):
                A[f"{t}@{scope(ef.get('to'))}"] += 1.5
            elif t == "state":
                st = ef.get("name")
                A[f"stateop:{ef.get('op')}"] += 0.5
            elif t in ("spawn", "vision", "attack_reset", "lock", "special"):
                A[t] += 1
            elif t in ("cooldown", "resource"):
                A[f"{t}:{ef.get('op')}"] += 1
    nums = [
        math.log1p(first_number(c.get("cooldown")) or 0) / math.log1p(200) if c else 0,
        min(first_number(c.get("range")) or 0, 2500) / 2500 if c else 0,
        min(first_number(c.get("cast_time")) or 0, 2) / 2 if c else 0,
        min(cc_dur, 3) / 3,
        min(dmg_n, 4) / 4,
    ]
    return A, nums


rows, feats = [], collections.Counter()
for f in sorted(MODELS.glob("*.json")):
    m = json.load(open(f, encoding="utf-8"))
    states = m.get("state", {})
    for key, ab in m["abilities"].items():
        A, nums = atoms_and_numbers(ab)
        used = {e.get("name") for ev in ab.get("events", []) for e in ev.get("do", []) if e.get("type") == "state"}
        used |= {ev.get("state") for ev in ab.get("events", []) if ev.get("state")}
        for s in used:
            if s in states:
                A[f"state:{states[s].get('kind')}"] += 1
        rows.append({"champion": m["champion"], "key": key, "slot": key[0], "name": ab.get("name"), "atoms": A, "nums": nums})
        feats.update(A.keys())

F = sorted(feats)
fi = {f: i for i, f in enumerate(F)}
X = np.zeros((len(rows), len(F)))
for i, r in enumerate(rows):
    for a, v in r["atoms"].items():
        X[i, fi[a]] = v
df = (X > 0).sum(0)
idf = np.log(len(rows) / (df + 1)) + 0.5
W = np.log1p(X) * idf
W /= np.linalg.norm(W, axis=1, keepdims=True) + 1e-12
NUM = np.array([r["nums"] for r in rows])
NS = 1 - np.abs(NUM[:, None, :] - NUM[None, :, :]).mean(2)
SIM = 0.8 * (W @ W.T) + 0.2 * NS


def label(r):
    zh = ZH.get(r["champion"], r["champion"])
    nm = NAMEZH.get((r["champion"], r["slot"])) if r["key"] == r["slot"] else r["name"]
    return f'{zh} {r["key"]} {nm or r["name"]}'


ab_nn = {}
for i, r in enumerate(rows):
    s = SIM[i].copy()
    s[[j for j, o in enumerate(rows) if o["champion"] == r["champion"]]] = -1
    ab_nn[f'{r["champion"]}/{r["key"]}'] = {"zh": label(r), "atoms": sorted(r["atoms"], key=lambda a: -r["atoms"][a])[:10],
                                            "nn": [[label(rows[j]), round(float(s[j]), 2)] for j in np.argsort(-s)[:6]]}

# champion similarity: main forms only (P Q W E R), extra forms join the pool of their slot
champs = sorted({r["champion"] for r in rows})
idx = {c: [i for i, r in enumerate(rows) if r["champion"] == c] for c in champs}


def champ_sim(a, b):
    pa = [i for i in idx[a] if rows[i]["slot"] == "P"]
    pb = [i for i in idx[b] if rows[i]["slot"] == "P"]
    qa = [i for i in idx[a] if rows[i]["slot"] != "P"]
    qb = [i for i in idx[b] if rows[i]["slot"] != "P"]
    M = SIM[np.ix_(qa, qb)]
    r_, c_ = linear_sum_assignment(-M)
    n = min(len(qa), len(qb))
    p = SIM[np.ix_(pa, pb)].max() if pa and pb else 0
    kit = (p + M[r_, c_].sum()) / (1 + n)
    return (1 - W_CHAMP) * kit + W_CHAMP * traits(a, b), [(qa[i], qb[j], float(M[i, j])) for i, j in zip(r_, c_)]


W_CHAMP = 0.25


def kit_profile(c):
    """share of AP / AD / tank scaling over all of the champion's damage effects"""
    v = np.zeros(3)
    for i in idx[c]:
        a = rows[i]["atoms"]
        v += [a.get("scale:AP", 0), a.get("scale:AD", 0), a.get("scale:tank", 0)]
    return v / (v.sum() or 1)


PROFILE = {c: kit_profile(c) for c in champs}


def traits(a, b):
    """champion-level traits: melee vs ranged, attack range, class, damage profile (same recipe as similarity.py)"""
    ra, rb = DD[a]["stats"]["attackrange"], DD[b]["stats"]["attackrange"]
    melee = float((ra < 300) == (rb < 300))
    rng = 1 - min(abs(ra - rb), 400) / 400
    ca, cb = set(DD[a]["tags"]), set(DD[b]["tags"])
    cls = len(ca & cb) / len(ca | cb)
    dmg = 1 - float(np.abs(PROFILE[a] - PROFILE[b]).sum()) / 2
    return 0.3 * melee + 0.15 * rng + 0.3 * cls + 0.25 * dmg


n = len(champs)
K = np.eye(n)
for i in range(n):
    for j in range(i + 1, n):
        K[i, j] = K[j, i] = champ_sim(champs[i], champs[j])[0]
off = K - np.eye(n)
champ_nn = {}
for i, c in enumerate(champs):
    nb = []
    for j in np.argsort(-off[i])[:8]:
        o = champs[int(j)]
        _, m = champ_sim(c, o)
        nb.append({"id": o, "zh": ZH.get(o, o), "sim": round(float(off[i, j]), 2),
                   "match": [[rows[a]["key"], label(rows[a]).split(" ", 2)[-1], rows[b]["key"], label(rows[b]).split(" ", 2)[-1],
                              round(v, 2)] for a, b, v in m]})
    champ_nn[c] = {"zh": ZH.get(c, c), "nn": nb}
pairs = sorted(((K[i, j], champs[i], champs[j]) for i in range(n) for j in range(i + 1, n)), reverse=True)
nnmax = off.max(1)
summary = {
    "abilities": len(rows), "champions": n, "features": len(F),
    "mean_sim": round(float(off.sum() / (n * (n - 1))), 3),
    "top_pairs": [[ZH.get(a, a), ZH.get(b, b), round(float(s), 2)] for s, a, b in pairs[:15]],
    "most_unique": [[ZH.get(champs[i], champs[i]), ZH.get(champs[int(off[i].argmax())]), round(float(nnmax[i]), 2)]
                    for i in np.argsort(nnmax)[:10]],
}
# 2-D map of the champion space: t-SNE on distance = 1 - similarity
from sklearn.manifold import TSNE
xy = TSNE(n_components=2, metric="precomputed", init="random", perplexity=12, random_state=3).fit_transform(np.clip(1 - K, 0, None))
xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
cmap = {c: [round(float(xy[i, 0]), 4), round(float(xy[i, 1]), 4), DD[c]["tags"][0]] for i, c in enumerate(champs)}
json.dump({"abilities": ab_nn, "champions": champ_nn, "summary": summary, "map": cmap},
          open(OUT / "model_similarity.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print(json.dumps(summary, ensure_ascii=False))
for k in ("Blitzcrank/Q", "Zed/R", "Yasuo/W", "Darius/E", "Ahri/E", "Zed/W", "Nidalee/Q"):
    if k in ab_nn:
        print(ab_nn[k]["zh"], "->", "; ".join(f"{a} {b}" for a, b in ab_nn[k]["nn"][:5]))
for c in ("Zed", "Ziggs", "Darius", "Yasuo", "LeeSin", "Garen", "Thresh"):
    if c in champ_nn:
        print(champ_nn[c]["zh"], "->", "; ".join(f'{x["zh"]} {x["sim"]}' for x in champ_nn[c]["nn"][:5]))

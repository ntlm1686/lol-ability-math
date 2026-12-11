"""Dota 2 heroes, on their own and next to League of Legends champions.

Data: OpenDota's dotaconstants (data/raw/dota: heroes.json, abilities.json, hero_abilities.json; MIT licence).
Dota's abilities have no hand-built event models here, so every ability is described by shared_text.atoms(): rules
over its English description plus range, cooldown, damage type, passive, ultimate, who it targets. League abilities
are described by the same rules from their tooltips when the two games are compared, so neither side gets richer
features than the other.

Run:  python src/dota.py out
Writes out/dota.json (Dota heroes, abilities, similarity, tests) and out/cross.json (Dota <-> League)."""
import json
import re
import sys
from pathlib import Path

import numpy as np

import shared_text as st

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "dota"

# Pairs of Dota heroes players commonly call alike, written down from game knowledge before any similarity was
# computed. Nothing is tuned on them.
DOTA_PAIRS = [("phantom_assassin", "juggernaut"), ("lina", "lion"), ("crystal_maiden", "lich"), ("drow_ranger", "sniper"),
              ("enigma", "magnataur"), ("tidehunter", "enigma"), ("riki", "bounty_hunter"), ("storm_spirit", "ember_spirit"),
              ("ember_spirit", "earth_spirit"), ("omniknight", "abaddon"), ("dazzle", "omniknight"), ("witch_doctor", "shadow_shaman"),
              ("venomancer", "viper"), ("ursa", "troll_warlord"), ("lycan", "beastmaster"), ("chen", "enchantress"),
              ("puck", "queenofpain"), ("sand_king", "earthshaker"), ("phantom_lancer", "naga_siren"), ("chaos_knight", "phantom_lancer"),
              ("terrorblade", "naga_siren")]
# Dota hero <-> League champion pairs players commonly draw, written down the same way (some are partly thematic).
CROSS_PAIRS = [("pudge", "Blitzcrank"), ("pudge", "Thresh"), ("axe", "Darius"), ("sniper", "Caitlyn"), ("lina", "Brand"),
               ("crystal_maiden", "Anivia"), ("riki", "Twitch"), ("antimage", "Kassadin"), ("faceless_void", "Ekko"),
               ("earthshaker", "Malphite"), ("mirana", "Ashe"), ("drow_ranger", "Ashe"), ("zuus", "Karthus"),
               ("phantom_assassin", "Tryndamere"), ("bloodseeker", "Warwick"), ("juggernaut", "MasterYi"), ("omniknight", "Kayle"),
               ("spirit_breaker", "Hecarim"), ("lion", "Veigar"), ("shadow_shaman", "Heimerdinger"), ("broodmother", "Elise"),
               ("treant", "Maokai"), ("kunkka", "Gangplank"), ("undying", "Yorick"), ("techies", "Teemo")]
ROLE_TO_CLASS = {"Carry": "Marksman", "Support": "Support", "Nuker": "Mage", "Disabler": "Tank", "Initiator": "Tank",
                 "Durable": "Tank", "Escape": "Assassin", "Pusher": "Fighter", "Jungler": "Fighter"}


def _beh(a):
    b = a.get("behavior") or []
    return b if isinstance(b, list) else [b]


def _str(v):
    return v if isinstance(v, str) else None


def dota_rows():
    """-> (rows, heroes): one row per ability a player has (innate passives and Invoker's invoked spells included;
    talents, empty slots and sub-abilities such as a 'land' or 'release' button left out). The ultimate is the
    active ability with three levels (or, failing that, the one in the sixth position)."""
    H = json.load(open(RAW / "heroes.json", encoding="utf-8"))
    A = json.load(open(RAW / "abilities.json", encoding="utf-8"))
    HA = json.load(open(RAW / "hero_abilities.json", encoding="utf-8"))
    zh = json.load(open(ROOT / "data" / "dota_zh.json", encoding="utf-8"))
    rows, heroes = [], {}
    for h in sorted(H.values(), key=lambda h: h["name"]):
        hk = h["name"][len("npc_dota_hero_"):]
        keep = []
        for i, n in enumerate(HA[h["name"]]["abilities"]):
            a = A.get(n, {})
            b = _beh(a)
            if n == "generic_hidden" or "_empty" in n or not a.get("dname") or not a.get("desc"):
                continue
            if "Hidden" in b and not ("Passive" in b or hk == "invoker"):
                continue
            keep.append((i, n, a, b))

        def levels(a):
            vals = [a.get("cd"), a.get("mc"), a.get("dmg")] + [x.get("value") for x in a.get("attrib", [])]
            return max([len(v) for v in vals if isinstance(v, list)] + [0])
        ults = {n for i, n, a, b in keep if levels(a) == 3 and "Passive" not in b}
        if not ults:
            ults = {n for i, n, a, b in keep if i == 5}
        heroes[hk] = {"name": h["localized_name"], "zh": zh.get(hk, h["localized_name"]), "roles": h.get("roles", []),
                      "attack": h.get("attack_type"), "attr": h.get("primary_attr"), "range": h.get("attack_range"),
                      "hp": h.get("base_health", 0) + 22 * (h.get("base_str") or 0), "armor": (h.get("base_armor") or 0) + (h.get("base_agi") or 0) / 6,
                      "ms": h.get("move_speed"), "id": h.get("id")}
        for i, n, a, b in keep:
            rng = max([st.last(x["value"]) or 0 for x in a.get("attrib", []) if x["key"] == "abilitycastrange"] + [0]) or None
            dt = {"Magical": "magic", "Physical": "physical", "Pure": "true"}.get(_str(a.get("dmg_type")))
            tt = _str(a.get("target_team"))
            tgt = "ally" if tt in ("Friendly", "Both") else "unit" if "Unit Target" in b else "point" if "Point Target" in b else "self"
            text = a["desc"] + " " + " ".join(x.get("header", "") for x in a.get("attrib", []) if not x.get("generated"))
            dm = a.get("dmg")
            deals = bool(dt) or (st.last(dm) or 0) > 0
            at = st.atoms(text, passive="Passive" in b, ult=n in ults, rng=rng, cd=st.first(a.get("cd")), dtype=dt, target=tgt, deals=deals)
            rows.append({"hero": hk, "id": n, "name": a["dname"], "desc": a["desc"], "ult": n in ults, "passive": "Passive" in b,
                         "range": rng, "cd": st.first(a.get("cd")), "atoms": sorted(at)})
    return rows, heroes


def lol_rows():
    """League abilities (main forms) through the same rules, from their tooltips"""
    AB = json.load(open(ROOT / "out" / "abilities.json", encoding="utf-8"))["abilities"]
    rows = []
    for r in AB:
        rg = r.get("range")
        rng = 25000 if isinstance(rg, str) and "global" in rg.lower() else st.first(rg)
        tg = {"unit": "unit", "self": "self", "location": "point", "direction": "point", "vector": "point"}.get(r.get("targeting"))
        if re.search(r"\ball(y|ies|ied)\b", (r.get("text") or "").lower()) and tg == "unit":
            tg = "ally"
        dt = {"magic": "magic", "physical": "physical", "true": "true", "mixed": "magic"}.get(str(r.get("damage_type")).lower())
        deals = bool(r.get("dmg")) or bool(r.get("dmg_formula"))
        at = st.atoms(r.get("text"), passive=r["slot"] == "P", ult=r["slot"] == "R", rng=rng, cd=st.first(r.get("cd")), dtype=dt, target=tg, deals=deals)
        rows.append({"hero": r["champion"], "id": f'{r["champion"]}/{r["slot"]}', "name": r.get("name_en"), "slot": r["slot"],
                     "ult": r["slot"] == "R", "passive": r["slot"] == "P", "range": rng, "cd": st.first(r.get("cd")), "atoms": sorted(at)})
    return rows


CAPS = {  # what a kit can do, counted over its abilities
    "hard_cc": r"^cc:hard$", "aoe_hard_cc": r"^cc:hard@area$", "slow": r"^cc:slow$", "silence": r"^cc:silence$", "displace": r"^cc:(pull|knockback)$",
    "aoe_damage": r"^damage@area$", "single_damage": r"^damage@one$", "dot": r"^damage:dot$", "pct_hp": r"^damage:pct_hp$", "execute": r"^execute$",
    "mobility": r"^move$", "blink": r"^move:blink$", "heal": r"^heal$", "shield": r"^shield$", "tough": r"^(tough|immune|cc_immune|evasion)$",
    "stealth": r"^stealth$", "steroid": r"^buff:(MS|AS|AD)$", "on_attack": r"^on_attack$", "crit": r"^crit$", "summon": r"^(summon|clone)$",
    "ally": r"^(ally|target:ally)$", "global": r"^(global|range:global)$", "debuff": r"^debuff:", "mana": r"^mana$", "passive": r"^kind:passive$",
    "channel": r"^channel$", "terrain": r"^terrain$",
}


def idf_vectors(rows):
    F = sorted({a for r in rows for a in r["atoms"]})
    fi = {f: i for i, f in enumerate(F)}
    X = np.zeros((len(rows), len(F)))
    for i, r in enumerate(rows):
        for a in r["atoms"]:
            X[i, fi[a]] = 1
    df = X.sum(0)
    W = X * (np.log(len(X) / (df + 1)) + 0.5)
    return W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12), F


def kit_parts(rows, W, owners):
    """per owner: ability indices, bag-of-features vector, capability profile (counts) -> dicts"""
    idx = {o: [i for i, r in enumerate(rows) if r["hero"] == o] for o in owners}
    bag = {o: W[idx[o]].sum(0) for o in owners}
    bag = {o: v / (np.linalg.norm(v) + 1e-12) for o, v in bag.items()}
    cap = {o: np.array([sum(any(re.search(p, a) for a in rows[i]["atoms"]) for i in idx[o]) for p in CAPS.values()], float) for o in owners}
    return idx, bag, cap


def soft_match(W, ia, ib):
    if not ia or not ib:
        return 0.0
    g = W[ia] @ W[ib].T
    return float((g.max(1).mean() + g.max(0).mean()) / 2)


def similarity(rows, W, owners_a, owners_b, traits, cap_z=None):
    """kit similarity between every a and b: 0.75 * (0.3 ability matching + 0.3 whole-kit bag + 0.4 capability profile)
    + 0.25 traits (the same split League uses). Capability counts are z-scored over both sides together."""
    owners = list(dict.fromkeys(list(owners_a) + list(owners_b)))
    idx, bag, cap = kit_parts(rows, W, owners)
    C = np.array([cap[o] for o in owners])
    Z = (C - C.mean(0)) / (C.std(0) + 1e-9)
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    zi = {o: Z[k] for k, o in enumerate(owners)}
    S = np.zeros((len(owners_a), len(owners_b)))
    for x, a in enumerate(owners_a):
        for y, b in enumerate(owners_b):
            if a == b:
                S[x, y] = 1.0
                continue
            kit = 0.3 * soft_match(W, idx[a], idx[b]) + 0.3 * float(bag[a] @ bag[b]) + 0.4 * (1 + float(zi[a] @ zi[b])) / 2
            S[x, y] = 0.75 * kit + 0.25 * traits(a, b)
    return S


def ranks(S, keys_a, keys_b, pairs, same=False):
    """rank of b in a's list (1 = most similar), skipping a itself when both sides are the same set; ties share the
    average rank (a coarse score that puts thirty candidates level with the answer does not get credit for rank 1)"""
    out = []
    for a, b in pairs:
        i, j = keys_a.index(a), keys_b.index(b)
        r = S[i].copy()
        if same:
            r[i] = -9
        eq = int((np.abs(r - r[j]) < 1e-9).sum()) - 1
        out.append(float((r > r[j] + 1e-9).sum()) + 1 + eq / 2)
    return out


def summary(rk, n):
    rk = np.array(rk)
    return {"n": len(rk), "top5": round(float((rk <= 5).mean()), 3), "top10": round(float((rk <= 10).mean()), 3),
            "median": float(np.median(rk)), "mean": round(float(rk.mean()), 1), "of": n, "random_median": round((n + 1) / 2, 1)}


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "out")
    drows, heroes = dota_rows()
    hk = sorted(heroes)
    W, F = idf_vectors(drows)

    def dtraits(a, b):
        A_, B_ = heroes[a], heroes[b]
        ra, rb = A_["range"] or 150, B_["range"] or 150
        ro = set(A_["roles"]) | set(B_["roles"])
        return (0.3 * float(A_["attack"] == B_["attack"]) + 0.15 * (1 - min(abs(ra - rb), 400) / 400)
                + 0.3 * (len(set(A_["roles"]) & set(B_["roles"])) / len(ro) if ro else 0) + 0.25 * float(A_["attr"] == B_["attr"]))
    S = similarity(drows, W, hk, hk, dtraits)
    T = np.array([[dtraits(a, b) if a != b else 1 for b in hk] for a in hk])
    dp = [p for p in DOTA_PAIRS if p[0] in heroes and p[1] in heroes]
    both = dp + [(b, a) for a, b in dp]
    test = {"pairs": [[a, b, *ranks(S, hk, hk, [(a, b)], True), *ranks(S, hk, hk, [(b, a)], True)] for a, b in dp],
            "kit": summary(ranks(S, hk, hk, both, True), len(hk) - 1), "traits_only": summary(ranks(T, hk, hk, both, True), len(hk) - 1)}
    print("Dota 内部：", len(drows), "个技能", len(hk), "个英雄 | 技能组", test["kit"], "| 只看定位和属性", test["traits_only"])

    # ---- Dota <-> League, both described by the same text rules
    lrows = lol_rows()
    allrows = drows + lrows
    W2, F2 = idf_vectors(allrows)
    DD = json.load(open(ROOT / "data" / "raw" / "ddragon_en.json", encoding="utf-8"))["data"]
    zl = json.load(open(ROOT / "data" / "raw" / "ddragon_zh.json", encoding="utf-8"))["data"]
    M = np.load(out / "model_sim.npz")
    mch = [str(c) for c in M["champs"]]
    lrows = [r for r in lrows if r["hero"] in mch]  # champions that also have a hand-built model
    allrows = drows + lrows
    W2, F2 = idf_vectors(allrows)
    champs = sorted({r["hero"] for r in lrows})

    def xtraits(a, b):  # a = Dota hero, b = League champion
        A_ = heroes[a]
        ra, rb = A_["range"] or 150, DD[b]["stats"]["attackrange"]
        mel_a, mel_b = A_["attack"] == "Melee", rb < 300
        cls = {ROLE_TO_CLASS[r] for r in A_["roles"][:2] if r in ROLE_TO_CLASS}
        return 0.45 * float(mel_a == mel_b) + 0.25 * (1 - min(abs(ra - rb), 400) / 400) + 0.3 * float(bool(cls & set(DD[b]["tags"])))
    X = similarity(allrows, W2, hk, champs, xtraits)
    cp = [p for p in CROSS_PAIRS if p[0] in heroes and p[1] in champs]
    r_d = ranks(X, hk, champs, cp)                                  # League partner's rank among 171 for the Dota hero
    r_l = ranks(X.T, champs, hk, [(b, a) for a, b in cp])          # Dota partner's rank among 128 for the champion
    XT = np.array([[xtraits(a, b) for b in champs] for a in hk])
    cross_test = {"pairs": [[a, b, x, y] for (a, b), x, y in zip(cp, r_d, r_l)],
                  "dota_to_lol": summary(r_d, len(champs)), "lol_to_dota": summary(r_l, len(hk)),
                  "traits_only": {"dota_to_lol": summary(ranks(XT, hk, champs, cp), len(champs)),
                                  "lol_to_dota": summary(ranks(XT.T, champs, hk, [(b, a) for a, b in cp]), len(hk))}}
    print("跨游戏：Dota 英雄在 LoL 榜上找搭档", cross_test["dota_to_lol"], "| LoL 英雄在 Dota 榜上找", cross_test["lol_to_dota"])
    print("   只看近战远程、射程、定位：", cross_test["traits_only"])

    # League with text rules only, against League's own models, on the League benchmark: how much do text rules lose?
    import benchmark as bm
    LT = similarity(lrows, *idf_vectors(lrows)[:1], champs, champs,
                    lambda a, b: 0.3 * float((DD[a]["stats"]["attackrange"] < 300) == (DD[b]["stats"]["attackrange"] < 300))
                    + 0.15 * (1 - min(abs(DD[a]["stats"]["attackrange"] - DD[b]["stats"]["attackrange"]), 400) / 400)
                    + 0.55 * len(set(DD[a]["tags"]) & set(DD[b]["tags"])) / len(set(DD[a]["tags"]) | set(DD[b]["tags"])))
    assert mch == champs
    lp = [p for p in bm.PAIRS + bm.PAIRS_FRESH if p[0] in champs and p[1] in champs]
    lol_check = {"text_rules": summary(ranks(LT, champs, champs, lp, True), len(champs) - 1),
                 "models": summary(ranks(M["champ"], champs, champs, lp, True), len(champs) - 1)}
    print("LoL 自己：只用说明文字", lol_check["text_rules"], "| 用手写模型（技能构造）", lol_check["models"])

    def top(Srow, keys, k=10, skip=None):
        o = [j for j in np.argsort(-Srow) if keys[j] != skip][:k]
        return [[keys[j], round(float(Srow[j]), 3)] for j in o]
    atoms_zh = {a: st.ZH.get(a, a) for a in F2}
    json.dump({"heroes": heroes, "abilities": drows, "keys": hk, "sim": np.round(S, 3).tolist(), "test": test, "features_zh": atoms_zh,
               "near": {h: top(S[i], hk, 10, h) for i, h in enumerate(hk)}},
              open(out / "dota.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump({"dota": hk, "lol": champs, "lol_zh": {c: zl[c]["name"] for c in champs if c in zl}, "sim": np.round(X, 3).tolist(),
               "test": cross_test, "lol_check": lol_check, "lol_atoms": {r["id"]: r["atoms"] for r in lrows},
               "near_lol": {h: top(X[i], champs, 8) for i, h in enumerate(hk)}, "near_dota": {c: top(X[:, j], hk, 8) for j, c in enumerate(champs)}},
              open(out / "cross.json", "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()

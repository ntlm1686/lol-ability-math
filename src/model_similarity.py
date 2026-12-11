"""Ability and champion similarity computed from the ability models (models/*.json).

Usage: python model_similarity.py <models_dir> <out_dir>

Each ability becomes a bag of structural features ("atoms") read off its model, written the way players
describe abilities rather than the way the model stores them:
  what it does     "cc:hard@area", "displace:pull", "move:dash@self", "status:immune@self", "heal@ally", ...
  families         stun / root / knock-up / charm ... all count as hard crowd control; untargetable / invulnerable /
                   stasis all count as "immune"; AS, AS_pct, bonus_AS_pct are all "AS"
  side and scope   self / ally / enemy, single target / area
  where and when   range bucket (melee ... global), ultimate or passive, triggers (on attack, on kill, ...)
  keywords         terrain, death / revive, clone, trap -- picked up from the model's free-text parts
plus a small numeric part (cooldown, range, cast time, cc duration, damage at the reference stats)
and the similarity of the official tooltip text, which covers what the structure does not express.

Ability similarity  = w_atom * cosine(atoms, IDF-weighted) + w_num * numeric closeness + w_text * cosine(tooltip TF-IDF)
Champion similarity = (1 - w_champ) * kit + w_champ * champion traits
                kit = mix of  (a) passive vs passive + best one-to-one matching of the other abilities (Hungarian)
                              (b) cosine of the two champions' whole-kit atom bags ("has a stealth somewhere")
benchmark.py measures how well the result agrees with how players group abilities and champions.
"""
import collections
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).parent))
from model_lib import evaluate

CFG = {"w_atom": 0.9, "w_num": 0.1, "w_text": 0.0, "w_champ": 0.25, "w_bag": 0.3, "w_prof": 0.4, "families": True}

HARD = {"stun", "root", "airborne", "suppress", "charm", "fear", "taunt", "sleep", "knockdown", "polymorph"}
IMMUNE = {"untargetable", "invulnerable", "stasis", "banished"}  # last: Dota models
STEALTH = {"stealth", "camouflage", "invisible"}
CC_IMMUNE = {"cc_immune", "unstoppable", "displacement_immune", "slow_immune", "debuff_immune", "debuff_immunity", "spell_immune"}
TOUGH = {"damage_reduction", "magic_damage_reduction", "physical_damage_reduction", "dodge", "dodge_basic_attacks",
         "block_basic_attacks", "min_health_threshold",
         "evasion", "damage_immunity", "physical_immunity", "attack_immune", "damage_block", "cannot_die", "ethereal"}
CLEANSE = {"cc_cleanse", "cleanse_cc", "cleanse_slows", "cleanse", "basic_dispel", "strong_dispel"}
KEYWORDS = {  # player concepts that the format has no field for: looked up in the model's free-text parts
    "terrain": r"terrain|wall|pillar|arena|地形|墙",
    "death": r"\bfatal|revive|rebirth|zombie|复活|死亡后|阵亡后|致命伤害",
    "clone": r"clone|decoy|分身|幻象",
    "trap": r"\btrap|mine\b|shroom|陷阱|蘑菇|地雷",
    "pet": r"turret|\bpet\b|tibbers|voidling|炮台|宠物|召唤物",
    "global": r"global|全图|全地图",
    "stealth": r"stealth|camouflage|invisible|隐身|伪装|隐形",
    "execute": r"execut|斩杀|处决",
}
REF = dict(AD=150, bAD=80, AP=100, HP=2500, bHP=1000, cur_hp=2500, missing_hp=0, hp_pct=1, armor=90, b_armor=50, MR=60,
           b_MR=20, mana=1000, max_mana=1000, b_mana=500, AS=1.0, b_AS=0.4, MS=380, b_MS=45, level=13, t_max_hp=2000,
           t_cur_hp=2000, t_missing_hp=0, t_hp_pct=1, t_bHP=1000, t_armor=80, t_MR=50, t_AP=100, t_AD=150, t_MS=345, dmg=100)


def side(sel, strict=False):
    """self / ally / enemy; with strict, anything that is not clearly an enemy (the ball, a clone, a pet) is "other" """
    s = str(sel or "").lower()
    if s.startswith("self") and "all" not in s:
        return "self"
    if "ally" in s or "allie" in s or "友" in s:
        return "ally"
    if strict and not re.search(r"enem|target|first|hit|敌|attacker|unit|monster|minion|champion|目标", s):
        return "other"
    return "enemy"


class Atoms(dict):
    """feature -> weight; a feature counts once per ability however often the model repeats it"""

    def add(self, name, weight=1.0):
        self[name] = max(self.get(name, 0), weight)

    def get0(self, name):
        return self.get(name, 0)


ROLE_ATOMS = ("use:engage", "cc:hard@area", "cc:hard@one", "execute", "move@self", "move:far", "displace@enemy", "helps_ally",
              "status:immune@self", "status:stealth@self", "range:global", "kw:terrain", "damage@area")


def scope(sel):
    s = str(sel or "").lower()
    if s in ("target", "ally", "self") or "first" in s or s.startswith("target"):
        return "one"
    return "area"


def first_number(v):
    if isinstance(v, (int, float)):
        return float(v)
    m = re.search(r"-?\d+(\.\d+)?", str(v))
    return float(m.group()) if m else None


def stat_family(stat):
    s = re.sub(r"(_pct|_flat|_total|^bonus_|^total_|_cap.*)", "", str(stat))
    s = {"HP_regen": "hp_regen", "slow_resistance": "slow_resist", "status_resistance": "status_resist", "base_AD": "AD",
         "base_AS": "AS", "MS_to_max": "MS", "MS_fixed": "MS", "MS_set": "MS", "MS_to_fixed": "MS", "crit_chance": "crit"}.get(s, s)
    return {"armor": "resist", "MR": "resist", "attack_range": "range"}.get(s, s)


def reach(v):
    """the furthest an ability reaches: a charged range such as "825 + 700 * min(charge_time / 1.25, 1)" counts fully charged"""
    if isinstance(v, str):
        full = re.sub(r"min\(([^()]|\([^()]*\))*,\s*([\d.]+)\)", r"\2", v)
        if re.fullmatch(r"[\d.\s+*]+", full):
            try:
                return float(eval(full, {"__builtins__": {}}))
            except Exception:
                pass
    return first_number(v)


def range_bucket(cast):
    r = cast.get("range")
    if r is None:
        return None
    if "global" in str(r).lower():
        return "global"
    n = reach(r)
    if n is None:
        return None
    return "melee" if n < 350 else "short" if n < 750 else "mid" if n < 1300 else "long" if n < 3000 else "global"


def atoms_and_numbers(key, ab, states, families=True, forms=0, patch_range=None):
    A = Atoms()
    c = dict(ab.get("cast", {}))
    # 147 aimed abilities have no range in the model (the wiki leaves it out for most skillshots): use the game data's
    if c.get("range") is None and patch_range and c.get("targeting") in ("direction", "location", "unit", "vector", "auto"):
        c["range"] = "global" if patch_range >= 20000 else patch_range
    slot = key[0]
    if slot == "R":
        A.add("slot:ultimate", 1.5)
    elif slot == "P":
        A.add("slot:passive", 1)
    if ab.get("kind") and ab["kind"] != "active":
        A.add(f"kind:{ab['kind']}", 1)
    if c:
        A.add(f"cast:{c.get('targeting', 'none')}", 0.7)
        if c.get("charges"):
            A.add("charges", 1)
        rb = range_bucket(c)
        if rb:
            A.add(f"range:{rb}", 3 if rb == "global" else 1)
    cc_dur, dmg_max, used = 0.0, 0.0, set()
    friendly = {str(ef.get("to")) for ev in ab.get("events", []) for ef in ev.get("do", []) if ef.get("type") in ("heal", "shield")}
    for ev in ab.get("events", []):
        w = ev.get("when")
        if w not in ("cast", "hit", "after", "custom"):
            A.add(f"on:{w}", 1.5 if w == "kill" else 1)
        if re.search(r"t_hp_pct|t_cur_hp|execut", str(ev.get("if") or "")):
            A.add("execute", 2)  # "if the target is below x% health"
        if ev.get("state"):
            used.add(ev["state"])
        for ef in ev.get("do", []):
            t = ef.get("type")
            if t == "damage":
                A.add(f"damage:{ef.get('dtype')}", 0.7)
                A.add(f"damage@{scope(ef.get('to'))}", 1)
                amt = str(ef.get("amount", ""))
                if "t_max_hp" in amt or "t_cur_hp" in amt:
                    A.add("damage:pct_hp", 1)
                if "t_missing_hp" in amt or "t_hp_pct" in amt:
                    A.add("execute", 2)
                for st, pat in (("AP", r"(?<!t_)\bAP\b"), ("AD", r"(?<!t_)\bb?AD\b"), ("tank", r"\b(b?HP|b_armor|b_MR|armor|MR)\b")):
                    if re.search(pat, amt):
                        A.add(f"scale:{st}", 0.5)
                try:
                    dmg_max = max(dmg_max, float(evaluate(ef.get("amount"), {**REF, "rank": ab.get("max_rank") or 1})))
                except Exception:
                    pass
            elif t == "cc":
                k, sd = ef.get("kind"), side(ef.get("to"))
                if sd == "self":
                    A.add("self_cc", 1)
                    continue
                fam = ("hard" if k in HARD else "soft") if families else k
                A.add(f"cc:{fam}@{scope(ef.get('to'))}", 2)
                A.add(f"cc:{k}", 1)
                d = first_number(ef.get("duration"))
                if d and k in HARD:
                    cc_dur = max(cc_dur, d)
            elif t == "move":
                k, sd = ef.get("kind"), side(ef.get("who"), strict=True)
                if sd == "self":
                    A.add("move@self", 1.5)
                    A.add(f"move:{k}@self", 1)
                    to = str(ef.get("to") or "")
                    if c.get("targeting") == "unit" or to in ("target", "first_hit"):
                        A.add("move:to_unit", 1)
                    if range_bucket(c) in ("long", "global"):
                        A.add("move:far", 2)
                elif sd == "ally":
                    A.add("move@ally", 2)
                elif sd == "enemy" and k != "knockup":  # a knock-up is already a hard cc
                    A.add("displace@enemy", 1.5)
                    A.add(f"displace:{k}", 1.5)
            elif t == "status":
                k, sd = ef.get("kind"), side(ef.get("to"), strict=True)  # a stealthed trap is not a stealthed champion
                fam = k
                if families:
                    fam = ("immune" if k in IMMUNE else "stealth" if k in STEALTH else "cc_immune" if k in CC_IMMUNE
                           else "tough" if k in TOUGH else "cleanse" if k in CLEANSE else k)
                A.add(f"status:{fam}@{sd}", 0.4 if k in ("revealed", "ghost") else 2)
            elif t == "buff":
                sd, st = side(ef.get("to")), stat_family(ef.get("stat")) if families else ef.get("stat")
                neg = str(ef.get("amount", "")).lstrip().startswith("-")
                if sd == "enemy" and not neg and (str(ef.get("to")) in friendly or side(ef.get("to"), True) == "other"):
                    sd = "ally"  # a bonus given to whoever this ability also heals or shields, or to a pet or carrier
                A.add(f"{'debuff' if sd == 'enemy' or neg else 'buff'}:{st}@{sd}", 1.5)
            elif t in ("heal", "shield"):
                sd = side(ef.get("to"))
                if sd == "enemy":
                    sd = "ally"  # nobody heals or shields the enemy: "target" here is the ally the ability is cast on
                A.add(f"{t}@{sd}", 2 if sd == "ally" else 1.5)
                if sd == "ally":
                    A.add("helps_ally", 1)
            elif t == "state":
                used.add(ef.get("name"))
            elif t == "cooldown":
                A.add("cooldown:refund", 1.5)
            elif t in ("spawn", "attack_reset", "resource"):
                A.add(t, 1)
            elif t in ("vision", "special"):
                A.add(t, 0.3)
    for s in used:
        if s in states:
            A.add(f"state:{states[s].get('kind')}", 0.5)
    text = json.dumps({k: v for k, v in ab.items() if k not in ("assumptions", "derived", "mimicked_by")}, ensure_ascii=False).lower()
    for kw, pat in KEYWORDS.items():
        if kw == "terrain":  # only abilities that put a wall on the map; the word alone also describes bouncing off one
            made = " ".join(f'{ef.get("entity")} {ef.get("note", "")} {ef.get("desc", "")}' for ev in ab.get("events", [])
                            for ef in ev.get("do", []) if ef.get("type") == "spawn").lower()
            if re.search(r"wall|pillar|arena|phalanx|不可通行|impassable", made) and not re.search(r"wind_wall|wall_of_pain", made):
                A.add("kw:terrain", 2)
            continue
        if kw in ("trap", "pet", "clone") and "spawn" not in A:
            continue  # only the ability that places the thing, not every ability whose notes mention it
            # (terrain: abilities that make a wall, not ones that merely bounce off or slam targets into one)
        if re.search(pat, text):
            A.add(f"kw:{kw}", 2)
    if slot == "R" and "damage:true" in A and "on:kill" in A and c.get("targeting") == "unit":
        A.add("execute", 2)  # a single-target true-damage ultimate that rewards the kill (Darius, Cho'Gath): players call it an execute
    if forms >= 3:  # a champion that switches between two sets of abilities (Jayce, Nidalee, Elise, Gnar ...)
        A.add("form_switcher", 2)
        if slot == "R":
            A.add("form_switch", 3)
    # what players use an ability FOR, which needs two things at once in the same ability
    hard = any(a.startswith("cc:hard@") for a in A)
    far = any(a in A for a in ("range:mid", "range:long", "range:global"))
    if hard and "move@self" in A:
        A.add("use:engage", 2)  # goes in and locks someone down (Leona E, Amumu Q, Malphite R)
    if (hard or "displace:pull" in A) and far and c.get("targeting") in ("direction", "vector") and slot != "R":
        A.add("use:catch", 2)  # a long skillshot that pins or drags one target (Blitzcrank Q, Morgana Q, Thresh Q)
    if slot == "R":  # players think of ultimates by their role: "a team-fight cc ult", "an execute ult"
        for a in ROLE_ATOMS:
            if a in A:
                A.add("ult&" + a, 1.5)
    rng = reach(c.get("range")) or (3000 if "global" in str(c.get("range")).lower() else 0)
    nums = [
        math.log1p(first_number(c.get("cooldown")) or 0) / math.log1p(200) if c else 0,
        min(rng, 3000) / 3000 if c else 0,
        min(first_number(c.get("cast_time")) or 0, 2) / 2 if c else 0,
        min(cc_dur, 3) / 3,
        math.log1p(min(max(dmg_max, 0), 1500)) / math.log1p(1500),
    ]
    return A, nums


def cosine_rows(X):
    df = (X > 0).sum(0)
    W = np.log1p(X) * (np.log(len(X) / (df + 1)) + 0.5)
    return W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)


PROFILE = {  # what a champion's kit can do, counted over its abilities: name -> regex over atom names
    "mobility": r"^move@self$", "long_move": r"^move:far$", "hard_cc": r"^cc:hard@", "soft_cc": r"^cc:soft@",
    "displace": r"^displace@enemy$", "helps_ally": r"^helps_ally$|^buff:.*@ally$|^status:.*@ally$|^move@ally$",
    "self_sustain": r"^(heal|shield)@self$", "steroid": r"^buff:(AS|AD|MS|range|AP|lifesteal)@self$",
    "tough": r"^status:(tough|immune|cc_immune)@self$|^buff:resist@self$", "stealth": r"^status:stealth@self$",
    "on_attack": r"^on:attack_hit$", "aoe_damage": r"^damage@area$", "single_damage": r"^damage@one$",
    "summons": r"^spawn$|^kw:pet$|^kw:trap$", "execute": r"^execute$", "pct_hp": r"^damage:pct_hp$",
    "debuff": r"^debuff:", "global": r"^range:global$", "resets": r"^cooldown:refund$|^on:kill$|^attack_reset$",
    "form_switcher": r"^form_switcher$",
    "engage": r"^use:engage$", "catch": r"^use:catch$", "aoe_cc_ult": r"^ult&cc:hard@area$",
}


PROFILE_WEIGHTING = True
ALL_WEIGHTS = (0.6, 0.2, 0.2)  # kit structure, combo outcome, play style


def profile_matrix(champs, idx, rows, DD):
    """-> one row per champion: capability counts, ability ranges, damage scaling shares and base stats, z-scored and normalised"""
    out = []
    for c in champs:
        ab = [rows[i] for i in idx[c]]
        v = [sum(any(re.search(pat, a) for a in r["atoms"]) for r in ab) for pat in PROFILE.values()]
        ranges = [r["nums"][1] for r in ab if r["nums"][1] > 0]
        sc = np.array([sum(r["atoms"].get(f"scale:{k}", 0) for r in ab) for k in ("AP", "AD", "tank")])
        st = DD[c]["stats"]
        v += [np.mean(ranges) if ranges else 0, max(ranges) if ranges else 0, *(sc / (sc.sum() or 1)),
              min(st["attackrange"], 650), float(st["attackrange"] < 300), st["hp"] + 17 * st["hpperlevel"],
              st["armor"] + 17 * st["armorperlevel"], st["movespeed"], st["attackspeedperlevel"],
              st["attackdamage"] + 17 * st["attackdamageperlevel"], float(DD[c]["partype"] in ("Mana",))]
        out.append(v)
    Z = np.array(out, float)
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-9)
    if PROFILE_WEIGHTING:
        # Not every capability says equally much about what kind of champion this is. Weight each one by how well
        # it separates Riot's six broad classes (variance between classes over variance within): being tanky or
        # having a team-fight ultimate counts for more than having an attack-speed slow somewhere in the kit.
        tags = sorted({DD[c]["tags"][0] for c in champs})
        g = np.array([tags.index(DD[c]["tags"][0]) for c in champs])
        between = sum((g == k).sum() * (Z[g == k].mean(0)) ** 2 for k in range(len(tags))) / (len(tags) - 1)
        within = sum(((Z[g == k] - Z[g == k].mean(0)) ** 2).sum(0) for k in range(len(tags))) / (len(champs) - len(tags))
        w = np.sqrt(np.clip(between / (within + 1e-9), 0.25, 16))
        Z = Z * (w / w.mean())
    Z[:, list(PROFILE).index("form_switcher")] *= 3  # rare and defining
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)


RATINGS = ("damage", "toughness", "control", "mobility", "utility")


def play_matrix(champs, raw_dir):
    """How a champion is played, as far as the data at hand says it: the lanes it is played in and Riot's own 1-3
    ratings of what it brings (damage, toughness, control, mobility, utility), from the wiki data. This is Riot's
    judgement, not match statistics. The wiki's subclass ("catcher", "vanguard" ...) is deliberately left out: the
    benchmark's champion groups are those subclasses, so using them would be marking our own homework.
    -> (similarity matrix, {champion: {"positions": [...], "ratings": [...]}})"""
    M = json.load(open(Path(raw_dir) / "meraki_champions.json", encoding="utf-8"))
    by = {**{v.get("key"): v for v in M.values()}, **M}
    info = {}
    for c in champs:
        m = by.get(c) or {}
        ar = m.get("attributeRatings") or {}
        info[c] = {"positions": m.get("positions") or [], "ratings": [ar.get(k, 0) for k in RATINGS],
                   "reliance": ar.get("abilityReliance", 50), "adaptive": m.get("adaptiveType")}
    n = len(champs)
    S = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = info[champs[i]], info[champs[j]]
            pa, pb = set(a["positions"]), set(b["positions"])
            lanes = len(pa & pb) / len(pa | pb) if pa | pb else 0
            rate = 1 - np.abs(np.array(a["ratings"]) - np.array(b["ratings"])).mean() / 2
            S[i, j] = S[j, i] = (0.4 * lanes + 0.4 * rate + 0.1 * (1 - abs(a["reliance"] - b["reliance"]) / 100)
                                 + 0.1 * float(a["adaptive"] == b["adaptive"]))
    return S, info


# Champions whose listed attack range is not the one they play with for most of the game.
# Kayle is listed as melee (175) but her passive makes her ranged (525) from level 6 on.
EFFECTIVE_ATTACK_RANGE = {"Kayle": 525}


def compute(models_dir, out_dir, cfg=CFG):
    """-> dict with the ability rows, the ability similarity matrix and the champion matrices"""
    models_dir, out_dir = Path(models_dir), Path(out_dir)
    DD = json.load(open(models_dir.parent / "data" / "raw" / "ddragon_en.json", encoding="utf-8"))["data"]
    for c, r in EFFECTIVE_ATTACK_RANGE.items():
        DD[c]["stats"]["attackrange"] = r
    AB = json.load(open(out_dir / "abilities.json", encoding="utf-8"))["abilities"]
    TEXT = {(r["champion"], r["slot"]): r.get("text") or "" for r in AB}
    RANGE = {(r["champion"], r["slot"]): r.get("range") for r in AB}
    rows, feats = [], collections.Counter()
    for f in sorted(models_dir.glob("*.json")):
        m = json.load(open(f, encoding="utf-8"))
        for key, ab in m["abilities"].items():
            # a stance switcher has second forms of its abilities and a model that talks about "forms" (Jayce, Nidalee, Elise, Gnar)
            talk = json.dumps([{a: b for a, b in ab.items() if a not in ("assumptions", "derived")} for ab in m["abilities"].values()],
                              ensure_ascii=False).lower()
            forms = sum(len(k) > 1 for k in m["abilities"]) if re.search(r"\bforms?\b|形态|transform|变身|变形", talk) and not re.search(r"evol|进化", talk) and not re.search(r"evol|进化", talk) else 0
            A, nums = atoms_and_numbers(key, ab, m.get("state", {}), cfg["families"], forms,
                                        RANGE.get((m["champion"], key)) if len(key) == 1 else None)
            rows.append({"champion": m["champion"], "key": key, "slot": key[0], "name": ab.get("name"), "atoms": A, "nums": nums,
                         "text": TEXT.get((m["champion"], key), "") if len(key) == 1 else ""})
            feats.update(A.keys())
    F = sorted(feats)
    fi = {f: i for i, f in enumerate(F)}
    X = np.zeros((len(rows), len(F)))
    for i, r in enumerate(rows):
        for a, v in r["atoms"].items():
            if not (cfg.get("drop") and re.search(cfg["drop"], a)):
                X[i, fi[a]] = v
    W = cosine_rows(X)
    S_atom = W @ W.T
    NUM = np.array([r["nums"] for r in rows])
    S_num = 1 - np.abs(NUM[:, None, :] - NUM[None, :, :]).mean(2)
    # tooltip text: only main forms have one; where either side has none, the other two parts carry the weight
    from sklearn.feature_extraction.text import TfidfVectorizer
    has = np.array([bool(r["text"]) for r in rows])
    T = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit_transform([r["text"] for r in rows])
    S_text = (T @ T.T).toarray()
    both = np.outer(has, has)
    wa, wn, wt = cfg["w_atom"], cfg["w_num"], cfg["w_text"]
    SIM = np.where(both, wa * S_atom + wn * S_num + wt * S_text, (wa * S_atom + wn * S_num) / max(wa + wn, 1e-9))

    champs = sorted({r["champion"] for r in rows})
    idx = {c: [i for i, r in enumerate(rows) if r["champion"] == c] for c in champs}
    BAG = cosine_rows(np.array([X[idx[c]].sum(0) for c in champs]))
    S_bag = BAG @ BAG.T
    P = profile_matrix(champs, idx, rows, DD)
    S_prof = (1 + P @ P.T) / 2
    prof = {}
    for c in champs:
        v = np.array([sum(rows[i]["atoms"].get(f"scale:{k}", 0) for i in idx[c]) for k in ("AP", "AD", "tank")])
        prof[c] = v / (v.sum() or 1)

    def traits(a, b):
        """champion-level traits: melee vs ranged, attack range, class, damage profile"""
        ra, rb = DD[a]["stats"]["attackrange"], DD[b]["stats"]["attackrange"]
        ca, cb = set(DD[a]["tags"]), set(DD[b]["tags"])
        return (0.3 * float((ra < 300) == (rb < 300)) + 0.15 * (1 - min(abs(ra - rb), 400) / 400)
                + 0.3 * len(ca & cb) / len(ca | cb) + 0.25 * (1 - float(np.abs(prof[a] - prof[b]).sum()) / 2))

    def match(a, b):
        pa = [i for i in idx[a] if rows[i]["slot"] == "P"]
        pb = [i for i in idx[b] if rows[i]["slot"] == "P"]
        qa = [i for i in idx[a] if rows[i]["slot"] != "P"]
        qb = [i for i in idx[b] if rows[i]["slot"] != "P"]
        M = SIM[np.ix_(qa, qb)]
        r_, c_ = linear_sum_assignment(-M)
        p = SIM[np.ix_(pa, pb)].max() if pa and pb else 0
        return (p + M[r_, c_].sum()) / (1 + min(len(qa), len(qb))), [(qa[i], qb[j], float(M[i, j])) for i, j in zip(r_, c_)]

    n = len(champs)
    # Units: every main-form ability, plus each small combo players actually chain (data/combos.json "mini": Jarvan's
    # E-Q, Amumu's Q into R) as one compound ability carrying the features of its parts. A champion's units each look
    # for their best counterpart among the other champion's units, so one button can answer three (Malphite's R and
    # Amumu's Q-R). This replaced the strict one-to-one matching in the score; the one-to-one pairs are still
    # returned for the page. Checked on the benchmark pairs with weights chosen leave-one-out: top-5 0.59 -> 0.64.
    cf = models_dir.parent / "data" / "combos.json"
    MINI = json.load(open(cf, encoding="utf-8")).get("mini", {}) if cf.exists() else {}
    UV, UO = [], []
    for ci, c in enumerate(champs):
        main = {rows[i]["key"]: i for i in idx[c] if len(rows[i]["key"]) == 1}
        for i in main.values():
            UV.append(W[i]); UO.append(ci)
        for seq in MINI.get(c, []):
            ks = [k for k in dict.fromkeys(seq) if k in main]
            if len(ks) >= 2:
                v = np.sum([W[main[k]] for k in ks], 0)
                UV.append(v / (np.linalg.norm(v) + 1e-12)); UO.append(ci)
    UV, UO = np.array(UV), np.array(UO)
    UG = UV @ UV.T
    uix = [np.nonzero(UO == i)[0] for i in range(n)]
    S_unit = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            g = UG[np.ix_(uix[i], uix[j])]
            S_unit[i, j] = S_unit[j, i] = (g.max(1).mean() + g.max(0).mean()) / 2
    K, KK, MATCH = np.eye(n), np.eye(n), {}
    PARTS = np.zeros((4, n, n))  # matched abilities, whole-kit bag, capability profile, traits
    for i in range(n):
        for j in range(i + 1, n):
            hung, pairs = match(champs[i], champs[j])
            hung = S_unit[i, j] if cfg.get("units", True) else hung
            kit = (1 - cfg["w_bag"] - cfg["w_prof"]) * hung + cfg["w_bag"] * S_bag[i, j] + cfg["w_prof"] * S_prof[i, j]
            PARTS[:, i, j] = PARTS[:, j, i] = hung, S_bag[i, j], S_prof[i, j], traits(champs[i], champs[j])
            KK[i, j] = KK[j, i] = kit
            K[i, j] = K[j, i] = (1 - cfg["w_champ"]) * kit + cfg["w_champ"] * traits(champs[i], champs[j])
            MATCH[(i, j)] = pairs
            MATCH[(j, i)] = [(b, a, v) for a, b, v in pairs]
    return {"rows": rows, "features": F, "W": W, "idx": idx, "ability": SIM, "ability_keys": [f'{r["champion"]}/{r["key"]}' for r in rows],
            "champs": champs, "champ": K, "champ_kit": KK, "play": play_matrix(champs, models_dir.parent / "data" / "raw"), "parts": PARTS, "match": MATCH, "mini": MINI, "DD": DD, "AB": AB}


ZH_WORDS = {
    "kind": {"passive": "被动型", "channel": "引导", "charged": "蓄力", "toggle": "开关"},
    "range": {"melee": "近身", "short": "短射程", "mid": "中射程", "long": "远射程", "global": "超远 / 全图"},
    "on": {"attack_hit": "普攻触发", "kill": "击杀触发", "recast": "可再次施放", "tick": "持续跳伤害或效果", "expire": "到期触发",
           "always": "常驻效果", "damage_dealt": "造成伤害时触发", "damage_taken": "受伤时触发", "ability_hit": "技能命中触发",
           "state_max": "叠满触发"},
    "cc": {"slow": "减速", "stun": "眩晕", "root": "禁锢", "airborne": "击飞", "suppress": "压制", "charm": "魅惑", "fear": "恐惧",
           "taunt": "嘲讽", "sleep": "睡眠", "silence": "沉默", "blind": "致盲", "disarm": "缴械", "ground": "禁足", "polymorph": "变形",
           "knockdown": "击落", "nearsight": "视野遮蔽"},
    "status": {"immune": "不可选中 / 无敌", "stealth": "隐身", "cc_immune": "免疫控制", "tough": "减伤", "cleanse": "净化",
               "revealed": "显形", "ghost": "无视碰撞", "spell_shield": "法术护盾", "grievous_wounds": "重伤", "ignore_terrain": "穿越地形"},
    "stat": {"AS": "攻速", "AD": "攻击力", "MS": "移速", "AP": "法强", "resist": "双抗", "range": "攻击距离", "HP": "生命值",
             "lifesteal": "吸血", "armor_pen": "护甲穿透", "magic_pen": "法术穿透", "crit": "暴击", "size": "体型", "tenacity": "韧性"},
    "side": {"self": "自己", "ally": "队友", "enemy": "敌人", "other": "召唤物"},
    "kw": {"terrain": "制造地形", "death": "死亡 / 复活机制", "clone": "分身", "trap": "陷阱", "pet": "宠物 / 炮台", "global": "全图",
           "execute": "斩杀"},
    "plain": {"charges": "充能", "damage@one": "单体伤害", "damage@area": "范围伤害", "damage:pct_hp": "百分比生命伤害",
              "damage:true": "真实伤害", "execute": "斩杀", "cc:hard@one": "单体硬控", "cc:hard@area": "范围硬控", "cc:soft@one": "单体软控",
              "cc:soft@area": "范围软控", "move@self": "自身位移", "move:dash@self": "冲刺", "move:blink@self": "闪现",
              "move:swap@self": "换位", "move:to_unit": "冲向目标", "move:far": "远距离位移", "move@ally": "移动队友",
              "displace@enemy": "强制移动敌人", "displace:pull": "拉拽", "displace:knockback": "击退", "heal@self": "回复自己",
              "heal@ally": "治疗队友", "shield@self": "给自己护盾", "shield@ally": "给队友护盾", "helps_ally": "帮助队友",
              "summon:fights": "召唤物会自己打人", "use:engage": "冲进去控人", "use:catch": "远程抓单", "cooldown:refund": "返还冷却", "spawn": "召唤 / 放置物", "attack_reset": "重置普攻", "form_switch": "切换形态",
              "self_cc": "施放时自己受限", "slot:ultimate": "大招"},
}


def zh_atom(a):
    """a short Chinese name for a feature, or None for bookkeeping features that are not worth showing"""
    W = ZH_WORDS
    if a in W["plain"]:
        return W["plain"][a]
    if a.startswith("ult&"):
        inner = zh_atom(a[4:])
        return f"大招：{inner}" if inner else None
    head, _, rest = a.partition(":")
    if head in ("kind", "range", "on", "kw"):
        return W[head].get(rest)
    if head == "cc":
        return W["cc"].get(rest)
    if head == "status":
        fam, _, sd = rest.partition("@")
        return f"{W['status'].get(fam, fam)}（{W['side'].get(sd, sd)}）" if fam in W["status"] else None
    if head in ("buff", "debuff"):
        st, _, sd = rest.partition("@")
        if st not in W["stat"]:
            return None
        return f"{'削弱' if head == 'debuff' else '强化'}{W['stat'][st]}（{W['side'].get(sd, sd)}）"
    return None


FINGER = [  # the champion "fingerprint": (label, unit, how to compute from the champion's ability rows and base stats)
    ("位移", "个技能", r"^move@self$"), ("硬控", "个技能", r"^cc:hard@"), ("软控", "个技能", r"^cc:soft@"),
    ("回复 / 护盾自己", "个技能", r"^(heal|shield)@self$"), ("减伤 / 免疫", "个技能", PROFILE["tough"]),
    ("帮助队友", "个技能", PROFILE["helps_ally"]), ("普攻相关", "个技能", r"^on:attack_hit$|^attack_reset$|^buff:(AS|range)@self$"),
    ("范围伤害", "个技能", r"^damage@area$"),
]


def fingerprints(D):
    rows, DD, out = D["rows"], D["DD"], {}
    for c in D["champs"]:
        ab = [rows[i] for i in D["idx"][c]]
        main = [r for r in ab if len(r["key"]) == 1]
        v = [sum(any(re.search(pat, a) for a in r["atoms"]) for r in main) for _, _, pat in FINGER]
        st = DD[c]["stats"]
        dmg = sum(math.expm1(r["nums"][4] * math.log1p(1500)) for r in main if r["slot"] != "P")
        v += [round(max([r["nums"][1] * 3000 for r in main] + [0])), round(dmg), st["attackrange"],
              round((st["hp"] + 17 * st["hpperlevel"]) * (1 + (st["armor"] + 17 * st["armorperlevel"]) / 100))]
        out[c] = v
    dims = [[n, u] for n, u, _ in FINGER] + [["最远技能射程", "码"], ["一套技能伤害（参考面板）", ""], ["普攻距离", "码"],
                                             ["18 级物理等效生命", ""]]
    M = np.array(list(out.values()), float)
    scale = [float(max(np.percentile(M[:, j], 97), 1)) for j in range(M.shape[1])]
    return {"dims": [[n, u, round(s_, 1)] for (n, u), s_ in zip(dims, scale)], "values": out}


def main():
    MODELS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
    D = compute(MODELS, OUT)
    rows, SIM, champs, K, DD = D["rows"], D["ability"], D["champs"], D["champ"], D["DD"]
    ZH = {r["champion"]: r["champion_zh"] for r in D["AB"]}
    NAMEZH = {(r["champion"], r["slot"]): r["name_zh"] for r in D["AB"]}

    def label(r):
        nm = NAMEZH.get((r["champion"], r["slot"])) if r["key"] == r["slot"] else r["name"]
        return f'{ZH.get(r["champion"], r["champion"])} {r["key"]} {nm or r["name"]}'

    ab_nn = {}
    for i, r in enumerate(rows):
        s = SIM[i].copy()
        s[[j for j, o in enumerate(rows) if o["champion"] == r["champion"]]] = -1
        ab_nn[f'{r["champion"]}/{r["key"]}'] = {"zh": label(r), "atoms": sorted(r["atoms"], key=lambda a: -r["atoms"][a])[:10],
                                                "nn": [[label(rows[j]), round(float(s[j]), 2)] for j in np.argsort(-s)[:6]]}
    n = len(champs)
    off = K - np.eye(n)
    champ_nn = {}
    for i, c in enumerate(champs):
        nb = []
        for j in np.argsort(-off[i])[:8]:
            j = int(j)
            nb.append({"id": champs[j], "zh": ZH.get(champs[j], champs[j]), "sim": round(float(off[i, j]), 2),
                       "match": [[rows[a]["key"], label(rows[a]).split(" ", 2)[-1], rows[b]["key"], label(rows[b]).split(" ", 2)[-1],
                                  round(v, 2)] for a, b, v in D["match"][(i, j)]]})
        champ_nn[c] = {"zh": ZH.get(c, c), "nn": nb}
    pairs = sorted(((K[i, j], champs[i], champs[j]) for i in range(n) for j in range(i + 1, n)), reverse=True)
    nnmax = off.max(1)
    summary = {
        "abilities": len(rows), "champions": n, "features": len(D["features"]), "weights": CFG,
        "mean_sim": round(float(off.sum() / (n * (n - 1))), 3),
        "top_pairs": [[ZH.get(a, a), ZH.get(b, b), round(float(s), 2)] for s, a, b in pairs[:15]],
        "most_unique": [[ZH.get(champs[i], champs[i]), ZH.get(champs[int(off[i].argmax())]), round(float(nnmax[i]), 2)]
                        for i in np.argsort(nnmax)[:10]],
    }
    PLAY, PINFO = D["play"]
    # what the whole combo does (combo.py), and the overall score: three views of "similar" in one number.
    # The 0.6 / 0.2 / 0.2 split is a round one near the best on benchmark.py; benchmark.py also reports the honest,
    # leave-one-pair-out figure. With the full rotation instead of the small-combo units that figure was a little
    # higher (top-5 0.64 against 0.55 on 22 pairs); the units are kept because full rotations are not how the game is played.
    import combo as combo_mod
    CP = json.load(open(OUT / "combo.json", encoding="utf-8")) if (OUT / "combo.json").exists() else None
    # what the small combos and single abilities do, matched unit to unit (not the full Q-W-E-R rotation, which nobody plays)
    COMBO = combo_mod.unit_similarity(CP["champions"], champs)[0] if CP else K
    COMBO_FULL = combo_mod.similarity(CP["champions"], champs) if CP else K
    ALL = ALL_WEIGHTS[0] * K + ALL_WEIGHTS[1] * COMBO + ALL_WEIGHTS[2] * PLAY
    np.savez(OUT / "model_sim.npz", ability=SIM, ability_keys=np.array(D["ability_keys"]), champ=K, champ_kit=D["champ_kit"],
             champ_play=PLAY, champ_combo=COMBO, champ_combo_full=COMBO_FULL, champ_all=ALL,
             champs=np.array(champs))
    # 2-D map of the champion space: t-SNE on distance = 1 - similarity
    from sklearn.manifold import TSNE
    xy = TSNE(n_components=2, metric="precomputed", init="random", perplexity=12, random_state=3).fit_transform(np.clip(1 - K, 0, None))
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
    cmap = {c: [round(float(xy[i, 0]), 4), round(float(xy[i, 1]), 4), DD[c]["tags"][0]] for i, c in enumerate(champs)}
    # what each slot is used for, read off the models (main forms only): share of abilities in the slot, in percent
    CAPS = {"伤害": r"^damage@", "范围伤害": r"^damage@area$", "硬控": r"^cc:hard@", "减速": r"^cc:slow$", "自身位移": r"^move@self$",
            "拉人/击退": r"^displace@enemy$", "回复自己": r"^heal@self$", "护盾自己": r"^shield@self$", "帮助队友": PROFILE["helps_ally"],
            "强化自身属性": PROFILE["steroid"], "减伤/免疫": PROFILE["tough"], "隐身": r"^status:stealth@self$",
            "召唤/放置物": r"^spawn$", "普攻触发": r"^on:attack_hit$"}
    main_rows = [r for r in rows if len(r["key"]) == 1]
    slot_caps = {cap: [round(100 * np.mean([any(re.search(pat, a) for a in r["atoms"]) for r in main_rows if r["slot"] == sl]))
                       for sl in "PQWER"] for cap, pat in CAPS.items()}
    extra = {}
    for name in ("tag_agreement.json", "benchmark.json"):
        if (OUT / name).exists():
            extra[name.split(".")[0]] = json.load(open(OUT / name, encoding="utf-8"))
    # everything the page needs to compare any two champions itself: sparse feature vectors, their Chinese names,
    # the numeric part, the champion similarity matrix and the fingerprints
    Wm, feats = D["W"], D["features"]
    compare = {
        "features": [zh_atom(f) for f in feats],
        "abilities": {f'{r["champion"]}/{r["key"]}': {"w": [[int(j), round(float(Wm[i, j]), 3)] for j in np.nonzero(Wm[i])[0]],
                                                      "n": [round(float(x), 3) for x in r["nums"]]}
                      for i, r in enumerate(rows) if len(r["key"]) == 1},
        "champs": champs, "sim": [[int(round(100 * K[i, j])) for j in range(n)] for i in range(n)],
        "play": [[int(round(100 * PLAY[i, j])) for j in range(n)] for i in range(n)],
        "combo": [[int(round(100 * COMBO[i, j])) for j in range(n)] for i in range(n)],
        "mini": {c: ["".join(q) for q in D["mini"].get(c, [])] for c in champs},
        "all": [[int(round(100 * ALL[i, j])) for j in range(n)] for i in range(n)], "all_weights": list(ALL_WEIGHTS),
        "play_info": {c: [PINFO[c]["positions"], PINFO[c]["ratings"]] for c in champs},
        "weights": [CFG["w_atom"], CFG["w_num"]], "finger": fingerprints(D),
    }
    for name in ("伤害", "坦度", "控制", "机动", "功能"):
        compare["finger"]["dims"].append([name + "（官方评分 1–3）", "", 3])
    for c in champs:
        compare["finger"]["values"][c] += PINFO[c]["ratings"]
    json.dump(compare, open(OUT / "compare.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    json.dump({"abilities": ab_nn, "champions": champ_nn, "summary": summary, "map": cmap, "slot_caps": slot_caps, **extra},
              open(OUT / "model_similarity.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print(json.dumps(summary, ensure_ascii=False))
    for k in ("Blitzcrank/Q", "Zed/R", "Shen/R", "Malphite/R", "Soraka/W", "Anivia/W", "Garen/R"):
        if k in ab_nn:
            print(ab_nn[k]["zh"], "->", "; ".join(f"{a} {b}" for a, b in ab_nn[k]["nn"][:5]))
    for c in ("Zed", "Thresh", "Soraka", "Xerath", "Yasuo", "Malphite", "Garen", "Ashe"):
        if c in champ_nn:
            print(champ_nn[c]["zh"], "->", "; ".join(f'{x["zh"]} {x["sim"]}' for x in champ_nn[c]["nn"][:5]))


if __name__ == "__main__":
    main()

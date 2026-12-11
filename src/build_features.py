"""Turn every League of Legends ability into a structured, numeric record.

Usage: python build_features.py <raw_dir> <out_dir>

Sources
  ddragon_en/zh.json   official Riot Data Dragon (current patch): names, cooldown, cost, range, tooltip text
  meraki_champions.json  community wiki dump (structured damage numbers, targeting, effect text)

One ability  a = (slot, form, targeting, tags, CD(rank), cost(rank), range, damage(rank, stats))
  damage(rank, stats) = base[rank] + sum_k ratio_k[rank] * stat_k
"""
import csv
import json
import re
import sys
from pathlib import Path

RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SLOTS = ["P", "Q", "W", "E", "R"]

# Reference stat block used only to compare damage formulas on one axis (a mid-game champion).
REF = {"AP": 100, "AD": 150, "bAD": 80, "bHP": 1000, "HP": 2500, "tMaxHP": 2500,
       "tMissHP": 1250, "tCurHP": 1250, "armor": 80, "MR": 50, "mana": 1000}

# Tag rules: regular expressions over the ability's English effect text.
TAG_RULES = {
    "stun": r"\bstun",
    "root": r"\broot|\bsnare|immobiliz",
    "airborne": r"knock(s|ed|ing)?[ -]?(them |him |her |it |the target |enemies )?(up|back|aside|down|away)|airborne|\bpull(s|ed|ing)? (them|him|her|enem|the target|all|nearby|in\b|champions)|\bfling",
    "suppress": r"suppress",
    "charm_fear_taunt": r"\bcharm|\bfear|\bflee|\btaunt|\bberserk",
    "sleep_poly": r"\bsleep|asleep|drowsy|polymorph",
    "slow": r"\bslow(ing|ed)\b|\bslows (?!affecting|on\b)|\bslow (them|enem|the|all|it|by|for)",
    "silence_blind_etc": r"\bsilenc|\bblind|\bdisarm|\bground(s|ed|ing)\b|nearsight|\bcripple",
    "dash": r"\bdash|\bleap|\blunge|\bjump|\bvault|\bcharges? (forward|toward|in)",
    "blink": r"\bblink|\bteleport",
    "ms_buff": r"bonus movement speed|gains? [^.]{0,40}movement speed|\bhaste",
    "heal": r"\bheal(s|ed|ing)?\b|restor\w+ [^.]{0,30}health|life steal|omnivamp|\bvamp",
    "shield": r"\bshield",
    "stealth": r"invisib|camouflag|stealth",
    "empowered_attack": r"next basic attack|basic attacks? [^.]{0,40}(deal|gain|appl|become|are empowered)|on-hit|on-attack|empower\w* [^.]{0,30}attack",
    "stat_buff": r"bonus attack speed|bonus attack damage|bonus armor|bonus magic resist|bonus ability power|bonus resistances|bonus attack range|bonus range",
    "defensive": r"damage reduction|reduc\w+ (incoming )?damage|invulnerab|untargetable|spell shield|unstoppable|crowd control immun|\bstasis|\bblock(s|ed|ing)?\b|\bdodge",
    "shred": r"armor reduction|magic resistance reduction|reduc\w+ [^.]{0,30}(armor|magic resist)|armor penetration|magic penetration",
    "summon": r"\bsummon|\bpet\b|\bclone|\bturret|\bspawn(s|ed|ing)?\b|\bplaces? a |\btrap",
    "terrain": r"impassable|\bwall\b|creat\w+ [^.]{0,30}terrain",
    "delayed": r"after (a |an )?(brief |short |\d|[\d.]+[- ]second)[^.]{0,20}(delay|second)|after a delay|\bdetonat|\bwind(s)? up|after [\d.]+ seconds",
    "channel": r"\bchannel",
    "recast": r"\brecast|can be cast again|second cast",
    "stacks": r"\bstack",
    "reveal": r"\breveal|grant\w* sight|true sight",
    "execute": r"\bexecut",
    "reset": r"reset(s|ting)? [^.]{0,40}cooldown|cooldown [^.]{0,30}(reset|refund)|refund",
    "global": r"\bglobal",
}
TAG_RULES = {k: re.compile(v, re.I) for k, v in TAG_RULES.items()}
HARD_CC = ["stun", "root", "airborne", "suppress", "charm_fear_taunt", "sleep_poly"]

NOT_DAMAGE = re.compile(r"reduc|minion|monster|non-champion|attack damage|increas|capped|threshold|stored|"
                        r"modifier|bonus damage|damage stored|per stack|structure|turret", re.I)
PER_TICK = re.compile(r"per (tick|second|half)|per hit|per bolt|per shot|per wave|per missile", re.I)


def strip_tags(s):
    s = re.sub(r"\{\{.*?\}\}", " ", s or "")
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def unit_key(u):
    u = re.sub(r"\s+", " ", u.strip().lower())
    if u == "":
        return "base"
    if "per 100" in u:
        return "other"
    if "target" in u or "enemy" in u:
        if "maximum health" in u:
            return "tMaxHP"
        if "missing health" in u:
            return "tMissHP"
        if "current health" in u:
            return "tCurHP"
        return "other"
    if u in ("% ap",):
        return "AP"
    if u == "% bonus ad":
        return "bAD"
    if u == "% ad":
        return "AD"
    if "bonus health" in u:
        return "bHP"
    if "maximum health" in u:
        return "HP"
    if "armor" in u:
        return "armor"
    if "magic resist" in u:
        return "MR"
    if "mana" in u:
        return "mana"
    if u == "%":
        return "pct"
    return "other"


def parse_leveling(lv):
    """-> {'base': [..per rank..], 'AP': [..], ...} ; ratios kept as fractions (0.6 = 60%)."""
    out = {}
    for mod in lv.get("modifiers", []):
        vals, units = mod.get("values", []), mod.get("units", [])
        if not vals:
            continue
        k = unit_key(units[0] if units else "")
        if k in ("other", "pct"):
            continue
        v = [float(x) for x in vals] if k == "base" else [float(x) / 100 for x in vals]
        if k in out and len(out[k]) == len(v):
            v = [a + b for a, b in zip(out[k], v)]
        out[k] = v
    return out


def evaluate(formula, rank=-1):
    return sum(v[rank] * (1 if k == "base" else REF[k]) for k, v in formula.items())


def fmt_range(v, pct=False):
    a, b = (v[0], v[-1])
    if pct:
        a, b = a * 100, b * 100
    f = lambda x: f"{x:g}" if abs(x - round(x)) > 1e-9 else f"{int(round(x))}"
    s = f(a) if abs(a - b) < 1e-9 else f"{f(a)}–{f(b)}"
    return s + ("%" if pct else "")


STAT_ZH = {"AP": "AP", "AD": "AD", "bAD": "额外AD", "bHP": "额外生命", "HP": "最大生命", "tMaxHP": "目标最大生命",
           "tMissHP": "目标已损生命", "tCurHP": "目标当前生命", "armor": "护甲", "MR": "魔抗", "mana": "法力"}


def formula_str(f):
    parts = []
    if "base" in f:
        parts.append(fmt_range(f["base"]))
    for k, v in f.items():
        if k != "base":
            parts.append(fmt_range(v, True) + " " + STAT_ZH[k])
    return " + ".join(parts)


def norm_targeting(t):
    t = (t or "").lower().split("/")[0].strip()
    return {"auto": "instant", "direction": "skillshot", "location": "ground", "unit": "point_click",
            "passive": "passive", "proximity": "proximity", "vector": "vector"}.get(t, "other")


def primary_category(tags, has_damage, aoe):
    if any(t in tags for t in HARD_CC):
        return "control"
    if "dash" in tags or "blink" in tags:
        return "mobility"
    if has_damage:
        if "empowered_attack" in tags:
            return "empowered_attack"
        return "aoe_damage" if aoe else "single_damage"
    if "heal" in tags or "shield" in tags:
        return "sustain"
    if "stealth" in tags or "defensive" in tags:
        return "defense"
    if "ms_buff" in tags or "stat_buff" in tags:
        return "buff"
    if "summon" in tags:
        return "summon"
    return "utility"


def main():
    dd_en = json.load(open(RAW / "ddragon_en.json", encoding="utf-8"))
    dd_zh = json.load(open(RAW / "ddragon_zh.json", encoding="utf-8"))["data"]
    meraki = json.load(open(RAW / "meraki_champions.json", encoding="utf-8"))
    meraki = {v["key"]: v for v in meraki.values()}
    patch = dd_en["version"]
    rows = []
    for cid, c in sorted(dd_en["data"].items()):
        z, m = dd_zh[cid], meraki.get(cid)
        for i, slot in enumerate(SLOTS):
            if slot == "P":
                sp, spz = c["passive"], z["passive"]
                dd_text = strip_tags(sp["description"])
                cd, cost, rng = [], [], None
            else:
                sp, spz = c["spells"][i - 1], z["spells"][i - 1]
                dd_text = strip_tags(sp["description"]) + " " + strip_tags(sp.get("tooltip", ""))
                cd, cost, rng = sp["cooldown"], sp["cost"], sp["range"][0]
            forms = m["abilities"].get(slot, []) if m else []
            ma = forms[0] if forms else None
            # text used for the rule-based labels: official tooltip + the wiki's one-line summary.
            # (the wiki's full effect text lists edge cases and produced too many false tags)
            label_text = dd_text + " " + ((ma.get("blurb") or "") if ma else "")
            tags = sorted(t for t, rx in TAG_RULES.items() if rx.search(label_text))
            # damage formulas
            best, best_name, dot = None, None, False
            dmg_type, aoe, targeting = "none", False, "passive" if slot == "P" else "other"
            if ma:
                dmg_type = {"MAGIC_DAMAGE": "magic", "PHYSICAL_DAMAGE": "physical", "TRUE_DAMAGE": "true",
                            "MIXED_DAMAGE": "mixed", "OTHER_DAMAGE": "mixed"}.get(ma.get("damageType"), "none")
                se = (ma.get("spellEffects") or "").lower()
                aoe = "aoe" in se or "area" in se
                dot = "dot" in se or "periodic" in se
                targeting = norm_targeting(ma.get("targeting"))
                for e in ma["effects"]:
                    for lv in e.get("leveling", []):
                        name = lv.get("attribute") or ""
                        if "damage" not in name.lower() or NOT_DAMAGE.search(name):
                            continue
                        f = parse_leveling(lv)
                        if not f:
                            continue
                        if PER_TICK.search(name):
                            dot = True
                        if best is None or evaluate(f) > evaluate(best):
                            best, best_name = f, name
                if slot == "P" and ma.get("cooldown") and not cd:
                    mods = ma["cooldown"].get("modifiers") or []
                    if mods:
                        cd = [float(x) for x in mods[0]["values"]]
                        if len(cd) > 6:  # per-level passive cooldown: keep endpoints
                            cd = [cd[0], cd[len(cd) // 2], cd[-1]]
            else:
                # no structured data (brand-new champion): fall back to tooltip text
                t = dd_text.lower()
                dmg_type = "magic" if "magic damage" in t else "physical" if "physical damage" in t else \
                    "true" if "true damage" in t else "none"
                aoe = bool(re.search(r"enemies|area|around|nearby", t)) and dmg_type != "none"
            has_damage = dmg_type != "none" or best is not None
            if has_damage:
                tags.append("damage")
            if aoe:
                tags.append("aoe")
            if dot:
                tags.append("dot")
            if best and any(k in best for k in ("tMaxHP", "tMissHP", "tCurHP")):
                tags.append("pct_health_damage")
            if best and "tMissHP" in best:
                tags.append("execute")
            if dmg_type == "true":
                tags.append("true_damage")
            tags = sorted(set(tags))
            rows.append({
                "champion": cid, "champion_zh": z["name"], "title_zh": z["title"], "classes": c["tags"],
                "release": (m or {}).get("releaseDate"), "labelled": bool(ma),
                "attack_range": c["stats"]["attackrange"], "resource": c["partype"],
                "slot": slot, "name_en": sp["name"], "name_zh": spz["name"],
                "targeting": targeting, "damage_type": dmg_type, "tags": tags,
                "category": primary_category(tags, has_damage, aoe),
                "cd": cd, "cost": cost, "range": rng,
                "dmg": best, "dmg_name": best_name, "dmg_formula": formula_str(best) if best else "",
                "dmg_ref_r1": round(evaluate(best, 0), 1) if best else None,
                "dmg_ref_max": round(evaluate(best, -1), 1) if best else None,
                "text": dd_text,
            })
    OUT.mkdir(exist_ok=True)
    json.dump({"patch": patch, "ref_stats": REF, "abilities": rows},
              open(OUT / "abilities.json", "w", encoding="utf-8"), ensure_ascii=False)
    with open(OUT / "abilities.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["champion", "champion_zh", "slot", "name_zh", "name_en", "category", "targeting", "damage_type",
                    "tags", "cd_rank1", "cd_max", "cost_rank1", "range", "dmg_formula", "dmg_ref_max"])
        for r in rows:
            w.writerow([r["champion"], r["champion_zh"], r["slot"], r["name_zh"], r["name_en"], r["category"],
                        r["targeting"], r["damage_type"], "|".join(r["tags"]),
                        r["cd"][0] if r["cd"] else "", r["cd"][-1] if r["cd"] else "",
                        r["cost"][0] if r["cost"] else "", r["range"] or "", r["dmg_formula"], r["dmg_ref_max"] or ""])
    print("patch", patch, "abilities", len(rows), "labelled", sum(r["labelled"] for r in rows))
    for r in rows:
        if r["champion"] in ("Darius", "Ahri"):
            print(r["champion_zh"], r["slot"], r["name_zh"], "|", r["category"], r["targeting"], r["damage_type"],
                  "|", ",".join(r["tags"]), "| CD", r["cd"], "|", r["dmg_formula"])


main()

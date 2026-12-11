"""Replace the keyword tags and categories in out/abilities.json by ones read off the ability models.

Usage: python model_tags.py <models_dir> <out_dir>     (run after build_features.py, before analyze.py)

build_features.py tags an ability by matching keywords in its English description; about a fifth of those
tags are wrong (a description that mentions "stun" does not always stun). Where a champion has a model, this
script derives the same tag vocabulary from what the model actually does and recomputes the category.
The keyword version is kept as rule_tags / rule_category; champions without a model keep it as their tags.
Also writes out/tag_agreement.json: how often the two versions disagree, per tag.
"""
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from model_similarity import atoms_and_numbers, first_number

MODELS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
HARD_CC = ["stun", "root", "airborne", "suppress", "charm_fear_taunt", "sleep_poly"]


def has(A, pattern):
    return any(re.search(pattern, a) for a in A)


def model_tags(key, ab, states, patch_range=None):
    A, _ = atoms_and_numbers(key, ab, states, patch_range=patch_range)
    cast_time = first_number(ab.get("cast", {}).get("cast_time")) or 0
    events = ab.get("events", [])
    dmg = lambda ev: any(f.get("type") == "damage" for f in ev.get("do", []))
    rules = {
        "stun": r"^cc:stun$", "root": r"^cc:root$", "airborne": r"^cc:(airborne|knockdown)$|^displace@enemy$",
        "suppress": r"^cc:suppress$", "charm_fear_taunt": r"^cc:(charm|fear|taunt)$", "sleep_poly": r"^cc:(sleep|polymorph)$",
        "slow": r"^cc:slow$", "silence_blind_etc": r"^cc:(silence|blind|disarm|ground|nearsight)$",
        "dash": r"^move:dash@self$", "blink": r"^move:(blink|swap)@self$",
        "ms_buff": r"^buff:MS@(self|ally)$", "stat_buff": r"^buff:(?!MS@)[^@]+@(self|ally)$",
        "heal": r"^heal@", "shield": r"^shield@", "stealth": r"^status:stealth@self$",
        "empowered_attack": r"^on:attack_hit$|^attack_reset$",
        "defensive": r"^status:(immune|cc_immune|tough|cleanse|spell_shield)@(self|ally)$",
        "shred": r"^debuff:resist@enemy$|^buff:(armor_pen|magic_pen|lethality)@self$",
        "terrain": r"^kw:terrain$", "channel": r"^kind:(channel|charged)$", "recast": r"^on:recast$",
        "stacks": r"^state:stack$", "reveal": r"^status:revealed@enemy$", "execute": r"^execute$|^kw:execute$",
        "reset": r"^cooldown:refund$", "global": r"^range:global$",
        "damage": r"^damage@", "aoe": r"^damage@area$", "true_damage": r"^damage:true$", "pct_health_damage": r"^damage:pct_hp$",
    }
    tags = {t for t, pat in rules.items() if has(A, pat)}
    if "spawn" in A and has(A, r"^state:entity$|^kw:(pet|clone|trap)$"):  # something that stays on the map, not a projectile
        tags.add("summon")
    if any(ev.get("when") == "tick" and dmg(ev) for ev in events):
        tags.add("dot")
    if any(ev.get("when") in ("after", "hit") and (first_number(ev.get("t")) or 0) >= max(0.5, cast_time + 0.25) for ev in events):
        tags.add("delayed")
    return sorted(tags)


def primary_category(tags):  # same priority as build_features.py
    if any(t in tags for t in HARD_CC):
        return "control"
    if "dash" in tags or "blink" in tags:
        return "mobility"
    if "damage" in tags:
        if "empowered_attack" in tags:
            return "empowered_attack"
        return "aoe_damage" if "aoe" in tags else "single_damage"
    if "heal" in tags or "shield" in tags:
        return "sustain"
    if "stealth" in tags or "defensive" in tags:
        return "defense"
    if "ms_buff" in tags or "stat_buff" in tags:
        return "buff"
    if "summon" in tags:
        return "summon"
    return "utility"


D = json.load(open(OUT / "abilities.json", encoding="utf-8"))
models = {f.stem: json.load(open(f, encoding="utf-8")) for f in MODELS.glob("*.json")}
agree, moved, n_model = collections.defaultdict(collections.Counter), collections.Counter(), 0
for r in D["abilities"]:
    r.setdefault("rule_tags", r["tags"])          # idempotent: a second run starts from the keyword version again
    r.setdefault("rule_category", r["category"])
    m = models.get(r["champion"])
    if not m or r["slot"] not in m["abilities"]:
        r["tags"], r["category"], r["tag_source"] = r["rule_tags"], r["rule_category"], "rule"
        continue
    n_model += 1
    r["tags"] = model_tags(r["slot"], m["abilities"][r["slot"]], m.get("state", {}), r.get("range"))
    r["category"], r["tag_source"] = primary_category(r["tags"]), "model"
    for t in set(r["tags"]) | set(r["rule_tags"]):
        agree[t][(t in r["rule_tags"], t in r["tags"])] += 1
    moved[(r["rule_category"], r["category"])] += 1
json.dump(D, open(OUT / "abilities.json", "w", encoding="utf-8"), ensure_ascii=False)
table = {}
for t, c in agree.items():
    rule, model, both = c[(True, False)] + c[(True, True)], c[(False, True)] + c[(True, True)], c[(True, True)]
    table[t] = {"rule": rule, "model": model, "both": both, "over_pct": round(100 * (rule - both) / max(rule, 1)),
                "miss_pct": round(100 * (model - both) / max(model, 1))}
table = dict(sorted(table.items(), key=lambda kv: -kv[1]["model"]))
same = sum(v for (a, b), v in moved.items() if a == b)
json.dump({"tags": table, "abilities": n_model, "category_same": same,
           "category_moves": [[a, b, v] for (a, b), v in moved.most_common() if a != b][:12]},
          open(OUT / "tag_agreement.json", "w", encoding="utf-8"), ensure_ascii=False)
print(f"{n_model} 个技能改用模型标签；类别不变 {same}（{100 * same / n_model:.0f}%）")
for t, v in table.items():
    print(f"  {t:<20} 规则 {v['rule']:4}  模型 {v['model']:4}  都有 {v['both']:4}  多报 {v['over_pct']:3}%  漏报 {v['miss_pct']:3}%")
print("类别变化最多：", [[a, b, v] for (a, b), v in moved.most_common() if a != b][:8])

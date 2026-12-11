"""Dota 2 heroes, on their own and next to League of Legends champions.

Data: OpenDota's dotaconstants (data/raw/dota: heroes.json, abilities.json, hero_abilities.json; MIT licence).
Dota's abilities have no hand-built event models here, so every ability is described by shared_text.atoms(): rules
over its English description plus range, cooldown, damage type, passive, ultimate, who it targets. League abilities
are described by the same rules from their tooltips when the two games are compared, so neither side gets richer
features than the other.

Run:  python src/dota.py out
Writes out/dota.json (Dota heroes, abilities, similarity, tests) and out/cross.json (Dota <-> League)."""
import json, os
import re
import sys
from pathlib import Path

import numpy as np

import shared_text as st
import summons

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
# Held-out checks, written 2026-12-11 before the Dota audit began and before seeing any score for them. The audit tunes only
# against the sets above; these are scored once at the end (their totals are printed, never pair by pair while tuning).
DOTA_FRESH = [("dark_seer", "magnataur"), ("legion_commander", "axe"), ("tusk", "earth_spirit"), ("windrunner", "mirana"),
              ("shadow_demon", "obsidian_destroyer"), ("leshrac", "lina"), ("arc_warden", "meepo"), ("treant", "furion"),
              ("lone_druid", "lycan"), ("silencer", "skywrath_mage"), ("kunkka", "tidehunter"), ("nyx_assassin", "riki"),
              ("clinkz", "riki"), ("lich", "ancient_apparition"), ("sven", "dragon_knight"), ("slardar", "spirit_breaker"),
              ("huskar", "bloodseeker"), ("razor", "viper"), ("templar_assassin", "phantom_assassin"), ("bane", "shadow_demon")]
CROSS_FRESH = [("spectre", "Nocturne"), ("rattletrap", "Blitzcrank"), ("necrolyte", "Urgot"), ("axe", "Garen"), ("abaddon", "Kayle"),
               ("dazzle", "Taric"), ("oracle", "Zilean"), ("phantom_lancer", "Shaco"), ("venomancer", "Singed"), ("lycan", "Warwick"),
               ("tidehunter", "Malphite"), ("clinkz", "Twitch"), ("magnataur", "Orianna"), ("enigma", "Amumu"), ("ursa", "Volibear")]
# A third held-out set, written after the first one had been looked at (for diagnosis only) and before any score for
# these pairs was seen; the configuration was fixed before it was scored.
DOTA_FRESH2 = [("bristleback", "centaur"), ("pugna", "obsidian_destroyer"), ("gyrocopter", "medusa"), ("jakiro", "lina"),
               ("techies", "templar_assassin"), ("earthshaker", "elder_titan"), ("mars", "legion_commander"), ("dark_willow", "puck"),
               ("slark", "weaver"), ("zuus", "skywrath_mage"), ("marci", "tusk"), ("pangolier", "earth_spirit"),
               ("primal_beast", "spirit_breaker"), ("hoodwink", "windrunner"), ("warlock", "undying"), ("abaddon", "oracle"),
               ("rubick", "morphling"), ("snapfire", "jakiro"), ("disruptor", "dark_seer"), ("night_stalker", "bloodseeker")]
# A fourth held-out set, written 2026-12-11 before the "summon that deals damage" capability was added and before any
# score for these pairs was seen. Venomancer / Zyra, the pair that prompted the change, is left out on purpose.
DOTA_FRESH3 = [("invoker", "rubick"), ("faceless_void", "enigma"), ("muerta", "drow_ranger"), ("kez", "phantom_assassin"),
               ("medusa", "luna"), ("shadow_shaman", "lion"), ("visage", "beastmaster"), ("furion", "broodmother"),
               ("winter_wyvern", "ancient_apparition"), ("doom_bringer", "silencer"), ("alchemist", "troll_warlord"),
               ("sven", "dawnbreaker"), ("tiny", "earthshaker"), ("ogre_magi", "lion"), ("death_prophet", "leshrac"),
               ("necrolyte", "abaddon"), ("bounty_hunter", "clinkz"), ("batrider", "phoenix")]
CROSS_FRESH3 = [("legion_commander", "Darius"), ("viper", "Cassiopeia"), ("death_prophet", "Karthus"), ("storm_spirit", "Kassadin"),
                ("weaver", "Ekko"), ("chaos_knight", "Shaco"), ("dazzle", "Soraka"), ("sven", "Garen"), ("night_stalker", "Nocturne"),
                ("lich", "Lissandra"), ("bristleback", "Rammus"), ("luna", "Diana"), ("treant", "Ivern"), ("bounty_hunter", "Evelynn"),
                ("invoker", "Ryze")]
# Pairs taken from published comparisons (2026-12-11), not from our own judgement: cyberpowerpc.com "Dota 2 and League
# of Legends characters with resemblance", sportskeeda (Corki -> Gyrocopter), the dotafire thread "Comparing Dota 2 heroes
# to LoL champions" and its replies (ultimates called copies of each other), the "Dota 2 but League Heroes" mod.
# Only gameplay comparisons, and only pairs that are in none of the sets above. Written before the summon-damage change
# and before any score for them was seen; scored once, together with the fourth set.
# Monkey King / Wukong and Naga Siren / Nami were in this list at first; they were taken out after scoring, because the
# two kits share a theme and not mechanics (the user's review) - the totals with them are on the page.
# Then every remaining pair was checked against both models with one rule: at least two abilities alike in mechanics,
# or the same ultimate mechanic and the same role. Out: Treant / Amumu (only the ultimate; a healer support against an
# engage tank), Alchemist / Singed (only the self-buff ultimate), Grimstroke / Hwei (painters, nothing alike in play).
CROSS_CONSENSUS = [("dragon_knight", "Shyvana"), ("tidehunter", "Amumu"), ("riki", "Shaco"),  # clearly alike
                   ("medusa", "Cassiopeia"), ("gyrocopter", "Corki"), ("ursa", "Warwick")]   # partly alike
# A fifth held-out set, written 2026-12-11 before the Dota combos existed and before any score for these pairs was seen.
# Each pair checked by the rule above (two abilities alike in mechanics, or the same ultimate mechanic and the same role).
DOTA_FRESH4 = [("queenofpain", "antimage"),        # blink + area nuke; blink + mana-based area ult
               ("vengefulspirit", "skywrath_mage"),
               ("slardar", "sven"),                # stun around self + armor shred / bash; melee strength carry-initiator
               ("faceless_void", "dark_seer"),     # area ult that holds a team in place + speed self-buff
               ("tusk", "spirit_breaker"),         # run-in initiator that knocks the target, then a big punch
               ("death_prophet", "pugna"),         # sustained area magic pusher, drains in a channel
               ("weaver", "riki"),                 # invisibility, blink-like movement, attack-based damage
               ("nyx_assassin", "lion"),           # line stun, mana burn, single-target nuke
               ("bloodseeker", "slark"),           # healing on hit/kill, chase speed, silence
               ("witch_doctor", "warlock"),        # bouncing / area disable, healing, damage ult over time
               ("tidehunter", "magnataur"),        # area stun ult that starts the fight; tanky melee initiator
               ("sand_king", "slardar"),           # area stun around self, blink-in initiator
               ("shadow_shaman", "rattletrap"),    # shackle / hold a target, pushing with units, ranged disabler
               ("ancient_apparition", "jakiro"),   # ice area damage, slows, long-range ult
               ]
CROSS_FRESH4 = [
                ("enigma", "Malphite"),            # big area hard-control ult that starts the fight
                ("lion", "Lissandra"),             # single-target hard disable, area root line
                ("crystal_maiden", "Lissandra"),   # channel / freeze area ult, slow and root
                ("bane", "Warwick"),               # channelled single-target suppress ult
                ("storm_spirit", "Ahri"),          # mobile mage, ult that moves the hero, pulls
                ("puck", "Ekko"),                  # phase / rewind-style escape, area silence / stun
                ("sven", "Olaf"),                  # self-buff ult that makes a melee carry hit hard, a thrown projectile
                ("troll_warlord", "Jax"),          # attack speed stacking melee/ranged switch duelists
                ("templar_assassin", "Kassadin"),  # blink, damage block, burst
                ("leshrac", "Cassiopeia"),         # sustained area magic damage, toggled / spammed
                ("doom_bringer", "Mordekaiser"),   # single-target ult that takes the enemy out of the fight
                ("faceless_void", "Zilean"),       # time-themed: area time stop / time reset
                ("ursa", "Udyr"),                  # melee jungler, attack speed stance, close-range slow
                ("necrolyte", "Vladimir")]         # area heal-damage pulse, self-sustain, ghost form
CROSS_FRESH2 = [("bane", "Malzahar"), ("faceless_void", "Bard"), ("centaur", "Hecarim"), ("marci", "LeeSin"), ("pangolier", "Rammus"),
                ("zuus", "Xerath"), ("lina", "Annie"), ("winter_wyvern", "Anivia"), ("tinker", "Heimerdinger"), ("mars", "Pantheon"),
                ("doom_bringer", "Malzahar"), ("templar_assassin", "Akali"), ("huskar", "DrMundo"), ("windrunner", "Ashe"), ("sniper", "Jhin")]
SUMMON_W = os.environ.get("DOTA_SUMMON", "1") == "1"  # "creates a unit that fights on its own" (src/summons.py)
UPTIME_W = float(os.environ.get("DOTA_UPTIME", "2"))  # weight of the control-per-minute capabilities
ULT_W = float(os.environ.get("DOTA_ULT", "0.2"))  # the ultimate is a hero's signature: 20% of the kit score (audit 2026-12-11)
USE_KEYS = os.environ.get("DOTA_KEYS", "1") == "1"
ROLE_TO_CLASS = {"Carry": "Marksman", "Support": "Support", "Nuker": "Mage", "Disabler": "Tank", "Initiator": "Tank",
                 "Durable": "Tank", "Escape": "Assassin", "Pusher": "Fighter", "Jungler": "Fighter"}


# buttons that only steer another ability (pick a remnant, spring the nearest trap, spit out the eaten unit...): not
# abilities of their own. Found by listing every hero with more than five abilities (audit 2026-12-11).
SUB_BUTTONS = {"ember_spirit_activate_fire_remnant", "templar_assassin_trap", "shadow_demon_shadow_poison_release",
               "phoenix_sun_ray_toggle_move", "snapfire_spit_creep", "dazzle_through_the_realm", "rattletrap_jetpack_toggle"}


# Dota abilities also list their numbers under stable key names (stun_duration, slow, illusion_duration...). These are
# more reliable than reading the description, so a key with a non-zero value adds the matching feature.
KEY_ATOMS = [(r"(^|_)(mini)?stun|max_stun|stone_duration", ["cc:stun"]), (r"root_duration|entangle", ["cc:root"]),
             (r"silence", ["cc:silence"]), (r"fear_duration", ["cc:fear"]), (r"disarm", ["cc:disarm"]),
             (r"^(?!.*resist)(.*_)?slow(_|$|_pct)|movespeed_slow|attackspeed_slow|movement_speed_debuff", ["cc:slow"]),
             (r"knockback_(distance|duration)|push_length", ["cc:knockback"]), (r"^pull_(duration|speed|distance)", ["cc:pull"]),
             (r"^(base_)?heal(_|$)|lifesteal|hp_regen|health_regen|heal_per_second", ["heal"]), (r"^illusion_duration|^images_count|^illusion_count", ["clone"]),
             (r"^bonus_armor|armor_per_stack|^damage_reduction|^bonus_magic_resist", ["tough"]), (r"armor_reduction", ["debuff:armor"]),
             (r"bonus_attack_speed|attack_speed_bonus", ["buff:AS"]), (r"bonus_attack_damage|attack_damage_bonus", ["buff:AD"]),
             (r"bonus_move(ment)?_?speed|movespeed_bonus|^speed_bonus|bonus_ms", ["buff:MS"]), (r"crit_(mult|chance)", ["crit"]),
             (r"^evasion", ["evasion"]), (r"abilitycharges|^max_charges", ["charges"]), (r"abilitychanneltime|^channel_time", ["channel"]),
             (r"invuln", ["immune"]), (r"barrier|shield", ["shield"]),
             (r"damage_per_second|burn_damage|^damage_interval|damage_tick", ["damage:dot"]), (r"pct_health_damage", ["damage:pct_hp"])]
if os.environ.get("DOTA_RADIUS", "1") == "1":
    KEY_ATOMS.append((r"(^|_)radius$|^area_of_effect$|^aoe$", ["aoe"]))
BEH_ATOMS = {"Channeled": "channel", "Attack Modifier": "on_attack", "AOE": "aoe"}


# keys about the caster's own drawback, an upgrade (Scepter / Shard) or a summoned unit's stats say nothing about the hero
KEY_SKIP = re.compile(r"self_|scepter|shard|golem|familiar|ward_|bear_|zombie|creep|spiderling|treant_|eidolon|tombstone")


def key_atoms(a, b):
    out = {BEH_ATOMS[x] for x in b if x in BEH_ATOMS}
    for x in a.get("attrib", []):
        if KEY_SKIP.search(x["key"].lower()):
            continue
        v = x.get("value")
        vs = v if isinstance(v, list) else [v]
        try:
            if not any(float(str(y).strip("%")) != 0 for y in vs):
                continue
        except ValueError:
            pass
        for rx, at in KEY_ATOMS:
            if re.search(rx, x["key"]):
                out.update(at)
    return out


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
            if n == "generic_hidden" or "_empty" in n or not a.get("dname") or n in SUB_BUTTONS:
                continue
            if not a.get("desc") and not [x for x in a.get("attrib", []) if x.get("header")]:
                continue  # nothing to read at all
            if "Hidden" in b and not ("Passive" in b or hk == "invoker"):
                continue
            keep.append((i, n, a, b))

        def levels(a):
            vals = [a.get("cd"), a.get("mc"), a.get("dmg")] + [x.get("value") for x in a.get("attrib", [])]
            return max([len(v) for v in vals if isinstance(v, list)] + [0])
        ults = {n for i, n, a, b in keep if levels(a) == 3}
        if not ults:
            ults = {n for i, n, a, b in keep if i == 5}
        heroes[hk] = {"name": h["localized_name"], "zh": zh.get(hk, h["localized_name"]), "roles": h.get("roles", []),
                      "attack": h.get("attack_type"), "attr": h.get("primary_attr"), "range": h.get("attack_range"),
                      "hp": h.get("base_health", 0) + 22 * (h.get("base_str") or 0), "armor": (h.get("base_armor") or 0) + (h.get("base_agi") or 0) / 6,
                      "ms": h.get("move_speed"), "id": h.get("id")}
        # one row per ability: the three Shadowraze buttons, Visage's two Stone Form buttons and pairs such as
        # "Attribute Shift (Agility Gain)" / "(Strength Gain)" are one ability with several buttons
        base = lambda a: re.sub(r"\s*\(.*\)$", "", a["dname"]).strip()
        groups = {}
        for i, n, a, b in keep:
            groups.setdefault(base(a), []).append((i, n, a, b))
        merged = []
        for name, g in groups.items():
            i, n, a, b = g[0]
            if len(g) > 1:
                a = dict(a, dname=name, desc=" ".join(dict.fromkeys(x[2].get("desc") or "" for x in g)).strip(),
                         attrib=[x for y in g for x in y[2].get("attrib", [])])
                b = sorted({x for y in g for x in y[3]})
                if any(y[1] in ults for y in g):
                    ults.add(n)
            merged.append((i, n, a, b))
        keep = merged
        for i, n, a, b in keep:
            rng = max([st.last(x["value"]) or 0 for x in a.get("attrib", []) if x["key"] == "abilitycastrange"] + [0]) or None
            dt = {"Magical": "magic", "Physical": "physical", "Pure": "true"}.get(_str(a.get("dmg_type")))
            tt = _str(a.get("target_team"))
            tgt = "ally" if tt in ("Friendly", "Both") else "unit" if "Unit Target" in b else "point" if "Point Target" in b else "self"
            heads = " ".join(x.get("header", "").strip(" :").lower() for x in a.get("attrib", []) if x.get("header") and not x.get("generated"))
            text = a["dname"] + ". " + (a.get("desc") or "") + " " + heads  # the name itself often says it (Hex, Black Hole)
            dm = a.get("dmg")
            deals = bool(dt) or (st.last(dm) or 0) > 0
            at = st.atoms(text, passive="Passive" in b, ult=n in ults, rng=rng, cd=st.first(a.get("cd")), dtype=dt, target=tgt, deals=deals,
                          extra=key_atoms(a, b) if USE_KEYS else None)
            rows.append({"hero": hk, "id": n, "name": a["dname"], "desc": a.get("desc") or ("（数据里没有说明，按数值项读：" + heads + "）"), "ult": n in ults, "passive": "Passive" in b,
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
        at = st.atoms((r.get("name_en") or "") + ". " + (r.get("text") or ""), passive=r["slot"] == "P", ult=r["slot"] == "R", rng=rng, cd=st.first(r.get("cd")), dtype=dt, target=tg, deals=deals)
        rows.append({"hero": r["champion"], "id": f'{r["champion"]}/{r["slot"]}', "name": r.get("name_en"), "slot": r["slot"],
                     "ult": r["slot"] == "R", "passive": r["slot"] == "P", "range": rng, "cd": st.first(r.get("cd")), "atoms": sorted(at)})
    return rows


SRC = os.environ.get("DOTA_SRC", "both")  # text: description rules only; model: hand-built models; both: union
HARD_CC = {"stun", "root", "airborne", "suppress", "charm", "fear", "taunt", "sleep", "knockdown", "polymorph"}


def _at_max(expr, ab, ctx):
    """value of a number / expression at the ability's top rank with reference stats; None if it cannot be computed"""
    import model_lib as ml
    if expr is None:
        return None
    try:
        return float(ml.evaluate(expr, {**ctx, **{k: 1 for k in ab.get("inputs", {})}, "rank": ab.get("max_rank") or 1}))
    except Exception:
        import model_similarity as ms
        return ms.first_number(expr)


def model_rows(models_dir, owner_field):
    """one row per ability of every hand-built model, described by the same atoms League's model similarity uses
    (model_similarity.atoms_and_numbers), plus what the uptime capabilities need: cooldown and control seconds"""
    import model_similarity as ms
    import model_lib as ml
    ctx = {**ms.REF, "STR": 60, "AGI": 50, "INT": 40, "b_STR": 20, "b_AGI": 15, "b_INT": 10, "primary": 60, "spell_amp": 0.1,
           "t_mana": 800, "t_max_mana": 1200, "t_STR": 60, "t_INT": 40}
    rows = []
    for f in sorted(Path(models_dir).glob("*.json")):
        m = json.load(open(f, encoding="utf-8"))
        owner = m.get(owner_field)
        talk = json.dumps([{a: b for a, b in ab.items() if a not in ("assumptions", "derived")} for ab in m["abilities"].values()],
                          ensure_ascii=False).lower()
        forms = sum(len(k) > 1 and k[1:].isdigit() for k in m["abilities"]) if re.search(r"\bforms?\b|形态|transform|变身|变形", talk) and not re.search(r"evol|进化", talk) else 0
        fight = summons.fighters(m) if SUMMON_W else set()
        for key, ab in m["abilities"].items():
            A, nums = ms.atoms_and_numbers(key, ab, m.get("state", {}), True, forms, None)
            if key in fight:
                A.add("summon:fights", 1)
            c = ab.get("cast", {}) or {}
            cd = _at_max(c.get("cooldown"), ab, ctx) if c.get("cooldown") not in (None, "", 0, "0") else None
            hard = soft = 0.0
            for ev, ef in ml.iter_effects(ab):
                if ef.get("type") != "cc" or ms.side(ef.get("to")) == "self":
                    continue
                d = _at_max(ef.get("duration"), ab, ctx) or 0
                if ef.get("kind") in HARD_CC:
                    hard += min(max(d, 0), 6)
                else:
                    soft += min(max(d, 0), 8)
            rows.append({"hero": owner, "id": f"{owner}/{key}", "key": key, "name": ab.get("name"), "ult": key[0] == "R",
                         "passive": key[0] == "P" or ab.get("kind") == "passive", "atoms": sorted(A), "cd": cd,
                         "hard_s": hard, "soft_s": soft})
    return rows


def uptime(rows, owners):
    """per owner: seconds of hard / soft control per minute from abilities with a cooldown (an ability that controls
    every 10 s counts six times more than one that does it every 60 s), and whether the hard control is on a basic ability"""
    out = {}
    for o in owners:
        hm = sm = 0.0
        basic_hard = 0
        for r in rows:
            if r["hero"] != o or not r.get("cd"):
                continue
            cd = max(r["cd"], 2)
            hm += 60 * r["hard_s"] / cd
            sm += 60 * r["soft_s"] / cd
            basic_hard += int(r["hard_s"] > 0 and not r["ult"])
        out[o] = [min(hm, 30), min(sm, 60), min(basic_hard, 3)]
    return out


MODEL_CAPS = None  # filled from model_similarity.PROFILE when the model source is used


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
    pats = list(CAPS.values()) + (list(MODEL_CAPS.values()) if MODEL_CAPS else [])
    cap = {o: np.array([sum(any(re.search(p, a) for a in rows[i]["atoms"]) for i in idx[o]) for p in pats], float) for o in owners}
    if UPTIME_W and any("hard_s" in rows[i] for o in owners for i in idx[o]):
        up = uptime(rows, owners)
        cap = {o: np.concatenate([cap[o], np.array(up[o])]) for o in owners}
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
    if set(owners_a) & set(owners_b):
        Z = (C - C.mean(0)) / (C.std(0) + 1e-9)
    else:  # two games: standardise each against its own game, so that Dota's longer cooldowns do not count as a difference
        Z = np.zeros_like(C)
        for side_ in (owners_a, owners_b):
            k = [owners.index(o) for o in side_]
            Z[k] = (C[k] - C[k].mean(0)) / (C[k].std(0) + 1e-9)
    if UPTIME_W != 1 and any("hard_s" in r for r in rows):
        Z[:, -3:] *= UPTIME_W
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    zi = {o: Z[k] for k, o in enumerate(owners)}
    ult = {o: [i for i in idx[o] if rows[i].get("ult")] for o in owners}
    S = np.zeros((len(owners_a), len(owners_b)))
    for x, a in enumerate(owners_a):
        for y, b in enumerate(owners_b):
            if a == b:
                S[x, y] = 1.0
                continue
            kit = 0.3 * soft_match(W, idx[a], idx[b]) + 0.3 * float(bag[a] @ bag[b]) + 0.4 * (1 + float(zi[a] @ zi[b])) / 2
            if ULT_W and ult[a] and ult[b]:
                kit = (1 - ULT_W) * kit + ULT_W * float((W[ult[a]] @ W[ult[b]].T).max())
            S[x, y] = 0.75 * kit + 0.25 * traits(a, b)
    return S


COMBO_W = float(os.environ.get("DOTA_COMBO", "0"))  # weight of what the combos do: 0, because on the tuned pairs 0.1-0.3 did not help (README)


def unit_vectors(profiles, keys):
    """every unit (one ability, or one small combo, played through the simulator) of these heroes, on League's unit
    measures (combo.UNIT_DIMS), transformed as combo.unit_similarity does, standardised within this set of heroes"""
    import combo
    U, owner, mini = [], [], []
    for i, k in enumerate(keys):
        for u in (profiles.get(k) or {}).get("units", []):
            U.append([u["v"][d] for d in combo.UNIT_DIMS]); owner.append(i); mini.append(u["mini"])
    M = np.array(U, float)
    for j, d in enumerate(combo.UNIT_DIMS):
        if d in ("dmg6", "sustain"):
            M[:, j] = np.log1p(M[:, j])
        if d == "reach":
            M[:, j] = np.minimum(M[:, j], 1500)
        if d in ("hard_cc", "hard_cc_area", "soft_cc", "dashes", "ally", "immune"):
            M[:, j] = np.sqrt(M[:, j])
    Z = np.clip((M - M.mean(0)) / (M.std(0) + 1e-9), -2.5, 2.5)
    wt = np.linalg.norm(Z, axis=1)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
    return Z, wt, np.array(owner), np.array(mini)


def combo_sim(PA, ka, PB, kb):
    """hero x hero from their units, as combo.unit_similarity: each thing a does (weighted by how much it does) looks for
    its closest counterpart among the things b does; averaged both ways. Each side is standardised within its own game,
    so that a Dota stun of 2 seconds and a League stun of 1.5 seconds both count as "a long stun" for their game."""
    same = ka is kb
    Za, wa, oa, _ = unit_vectors(PA, ka)
    Zb, wb, ob, _ = (Za, wa, oa, None) if same else unit_vectors(PB, kb)
    S = (1 + Za @ Zb.T) / 2
    ia = [np.nonzero(oa == i)[0] for i in range(len(ka))]
    ib = [np.nonzero(ob == j)[0] for j in range(len(kb))]
    D1, D2 = np.full((len(ka), len(kb)), 0.5), np.full((len(ka), len(kb)), 0.5)
    for i, x in enumerate(ia):
        for j, y in enumerate(ib):
            if len(x) and len(y):
                g = S[np.ix_(x, y)]
                D1[i, j] = (wa[x] * g.max(1)).sum() / (wa[x].sum() + 1e-9)
                D2[i, j] = (wb[y] * g.max(0)).sum() / (wb[y].sum() + 1e-9)
    return (D1 + D2) / 2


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


def game_rows(game, text_rows):
    """the rows similarity runs on, from the source DOTA_SRC names; text rows are kept for display"""
    if SRC == "text":
        return text_rows
    global MODEL_CAPS
    import model_similarity as ms
    MODEL_CAPS = {"m:" + k: v for k, v in ms.PROFILE.items()}
    if SUMMON_W:
        MODEL_CAPS["m:summon_fights"] = r"^summon:fights$"
    mr = model_rows(ROOT / ("models_dota" if game == "dota" else "models"), "hero" if game == "dota" else "champion")
    if SRC == "both":
        if game == "dota":
            import dota_source as ds
            by_id = {r["id"]: r for r in text_rows}
            tmap = {}
            for h in {r["hero"] for r in mr}:
                for key, ids, row in ds.slots(h):
                    tmap[f"{h}/{key}"] = by_id.get(row["id"])
        else:
            tmap = {r["id"]: r for r in text_rows}
        for r in mr:
            t = tmap.get(r["id"])
            if t:
                r["atoms"] = sorted(set(r["atoms"]) | {"t:" + a for a in t["atoms"]})
    if game == "dota":  # the page shows the description next to the features
        import dota_source as ds
        by_id = {r["id"]: r for r in text_rows}
        for h in {r["hero"] for r in mr}:
            for key, ids, row in ds.slots(h):
                for r in mr:
                    if r["id"] == f"{h}/{key}":
                        r["desc"] = by_id[row["id"]]["desc"] if row["id"] in by_id else ""
                        r["name"] = row["name"]
    return mr


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "out")
    text_drows, heroes = dota_rows()
    drows = game_rows("dota", text_drows)
    hk = sorted(heroes)
    W, F = idf_vectors(drows)

    def dtraits(a, b):
        A_, B_ = heroes[a], heroes[b]
        ra, rb = A_["range"] or 150, B_["range"] or 150
        ro = set(A_["roles"]) | set(B_["roles"])
        return (0.3 * float(A_["attack"] == B_["attack"]) + 0.15 * (1 - min(abs(ra - rb), 400) / 400)
                + 0.3 * (len(set(A_["roles"]) & set(B_["roles"])) / len(ro) if ro else 0) + 0.25 * float(A_["attr"] == B_["attr"]))
    S = similarity(drows, W, hk, hk, dtraits)
    CPD = json.load(open(out / "combo_dota.json", encoding="utf-8"))["heroes"] if COMBO_W and (out / "combo_dota.json").exists() else None
    if CPD:
        S = (1 - COMBO_W) * S + COMBO_W * combo_sim(CPD, hk, CPD, hk)
    T = np.array([[dtraits(a, b) if a != b else 1 for b in hk] for a in hk])
    dp = [p for p in DOTA_PAIRS if p[0] in heroes and p[1] in heroes]
    both = dp + [(b, a) for a, b in dp]
    test = {"pairs": [[a, b, *ranks(S, hk, hk, [(a, b)], True), *ranks(S, hk, hk, [(b, a)], True)] for a, b in dp],
            "kit": summary(ranks(S, hk, hk, both, True), len(hk) - 1), "traits_only": summary(ranks(T, hk, hk, both, True), len(hk) - 1)}
    df = [p for p in DOTA_FRESH + DOTA_FRESH2 if p[0] in heroes and p[1] in heroes]
    assert len(df) == len(DOTA_FRESH + DOTA_FRESH2), set(DOTA_FRESH + DOTA_FRESH2) - set(df)
    test["fresh"] = summary(ranks(S, hk, hk, df + [(b, a) for a, b in df], True), len(hk) - 1)
    test["fresh_pairs"] = [[a, b, *ranks(S, hk, hk, [(a, b)], True), *ranks(S, hk, hk, [(b, a)], True)] for a, b in df]
    test["fresh_traits"] = summary(ranks(T, hk, hk, df + [(b, a) for a, b in df], True), len(hk) - 1)
    d2 = [p for p in df if p in DOTA_FRESH2]
    test["fresh2"] = summary(ranks(S, hk, hk, d2 + [(b, a) for a, b in d2], True), len(hk) - 1)
    if os.environ.get("SHOW_FRESH"):
        print("Dota 新题（两套合计）：", test["fresh"], "| 第三套单独：", test["fresh2"], "| 只看定位属性：", test["fresh_traits"])
    print("Dota 内部：", len(drows), "个技能", len(hk), "个英雄 | 技能组", test["kit"], "| 只看定位和属性", test["traits_only"])

    # ---- Dota <-> League, both described by the same text rules
    text_lrows = lol_rows()
    DD = json.load(open(ROOT / "data" / "raw" / "ddragon_en.json", encoding="utf-8"))["data"]
    zl = json.load(open(ROOT / "data" / "raw" / "ddragon_zh.json", encoding="utf-8"))["data"]
    M = np.load(out / "model_sim.npz")
    mch = [str(c) for c in M["champs"]]
    text_lrows = [r for r in text_lrows if r["hero"] in mch]  # champions that also have a hand-built model
    lrows = game_rows("lol", text_lrows)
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
    CPL = json.load(open(out / "combo.json", encoding="utf-8"))["champions"] if CPD else None
    if CPD and CPL:
        X = (1 - COMBO_W) * X + COMBO_W * combo_sim(CPD, hk, CPL, champs)
    cp = [p for p in CROSS_PAIRS if p[0] in heroes and p[1] in champs]
    r_d = ranks(X, hk, champs, cp)                                  # League partner's rank among 171 for the Dota hero
    r_l = ranks(X.T, champs, hk, [(b, a) for a, b in cp])          # Dota partner's rank among 128 for the champion
    XT = np.array([[xtraits(a, b) for b in champs] for a in hk])
    cross_test = {"pairs": [[a, b, x, y] for (a, b), x, y in zip(cp, r_d, r_l)],
                  "dota_to_lol": summary(r_d, len(champs)), "lol_to_dota": summary(r_l, len(hk)),
                  "traits_only": {"dota_to_lol": summary(ranks(XT, hk, champs, cp), len(champs)),
                                  "lol_to_dota": summary(ranks(XT.T, champs, hk, [(b, a) for a, b in cp]), len(hk))}}
    cf = [p for p in CROSS_FRESH + CROSS_FRESH2 if p[0] in heroes and p[1] in champs]
    assert len(cf) == len(CROSS_FRESH + CROSS_FRESH2), set(CROSS_FRESH + CROSS_FRESH2) - set(cf)
    f_d, f_l = ranks(X, hk, champs, cf), ranks(X.T, champs, hk, [(b, a) for a, b in cf])
    cross_test["fresh"] = {"dota_to_lol": summary(f_d, len(champs)), "lol_to_dota": summary(f_l, len(hk))}
    cross_test["fresh_pairs"] = [[a, b, x, y] for (a, b), x, y in zip(cf, f_d, f_l)]
    XT_ = np.array([[xtraits(a, b) for b in champs] for a in hk])
    cross_test["fresh_traits"] = {"dota_to_lol": summary(ranks(XT_, hk, champs, cf), len(champs)),
                                  "lol_to_dota": summary(ranks(XT_.T, champs, hk, [(b, a) for a, b in cf]), len(hk))}
    c2 = [k for k, p in enumerate(cf) if p in CROSS_FRESH2]
    cross_test["fresh2"] = {"dota_to_lol": summary([f_d[k] for k in c2], len(champs)), "lol_to_dota": summary([f_l[k] for k in c2], len(hk))}
    if os.environ.get("SHOW_FRESH"):
        print("跨游戏新题（两套合计）：", cross_test["fresh"], "| 只看近战远程定位：", cross_test["fresh_traits"])
    print("跨游戏：Dota 英雄在 LoL 榜上找搭档", cross_test["dota_to_lol"], "| LoL 英雄在 Dota 榜上找", cross_test["lol_to_dota"])
    print("   只看近战远程、射程、定位：", cross_test["traits_only"])

    # League with text rules only, against League's own models, on the League benchmark: how much do text rules lose?
    import benchmark as bm
    LT = similarity(text_lrows, *idf_vectors(text_lrows)[:1], champs, champs,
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
    import model_similarity as ms

    def zh(a):  # model features by their Chinese name; description-rule features ("t:") by theirs; bookkeeping ones hidden
        if a.startswith("t:"):
            return st.ZH.get(a[2:], a[2:])
        return ms.zh_atom(a) if SRC != "text" else st.ZH.get(a, a)
    atoms_zh = {a: z for a in F2 for z in [zh(a)] if z}
    # what the page needs to draw each ability from above: how it is cast, how far, how wide, and whether the hero moves
    for r in drows:
        mf = ROOT / "models_dota" / (r["hero"] + ".json")
        ab = json.load(open(mf, encoding="utf-8"))["abilities"].get(r["key"], {}) if mf.exists() else {}
        c = ab.get("cast") or {}
        toplvl = lambda v: (json.loads(v)[-1] if isinstance(v, str) and re.fullmatch(r"\[[\d.,\s]+\]", v) else v)  # a rank list: its top level
        r["cast"] = {k: toplvl(c[k]) for k in ("targeting", "range", "radius", "width", "angle") if c.get(k) is not None}
        r["dash"] = any(ef.get("type") == "move" and ef.get("who") == "self" for ev in ab.get("events", []) for ef in ev.get("do", []))
    # each hero's signature small combos as the simulator plays them, for the page (not in the score: COMBO_W)
    if (out / "combo_dota.json").exists():
        for h, p in json.load(open(out / "combo_dota.json", encoding="utf-8"))["heroes"].items():
            if h in heroes:
                heroes[h]["combo"] = {"full": p["order"], "v": p["v"], "mini": [{"seq": u["seq"], "v": u["v"]} for u in p["units"] if u["mini"]]}
    atoms_zh.update({a: z for r in lrows for a in r["atoms"] if a not in atoms_zh for z in [zh(a)] if z})
    json.dump({"heroes": heroes, "abilities": drows, "keys": hk, "sim": np.round(S, 3).tolist(), "test": test, "features_zh": atoms_zh,
               "near": {h: top(S[i], hk, 10, h) for i, h in enumerate(hk)}},
              open(out / "dota.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump({"dota": hk, "lol": champs, "lol_zh": {c: zl[c]["name"] for c in champs if c in zl}, "sim": np.round(X, 3).tolist(),
               "test": cross_test, "lol_check": lol_check, "lol_atoms": {r["id"]: r["atoms"] for r in lrows},
               "near_lol": {h: top(X[i], champs, 8) for i, h in enumerate(hk)}, "near_dota": {c: top(X[:, j], hk, 8) for j, c in enumerate(champs)}},
              open(out / "cross.json", "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()

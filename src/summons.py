"""Which abilities create a unit that fights on its own (attacks or deals damage): Zyra's plants, Annie's Tibbers,
Heimerdinger's turrets, Venomancer's plague wards, Lone Druid's bear... Used as one capability in dota.py.

A spawn counts when (a) the spawn effect carries attack / damage numbers, (b) the spawned thing's name is a fighting
unit, or (c) a damage effect elsewhere in the same model names it. Walls, seeds, wards that only see, illusions of the
hero (those are their own capability) and decoys do not count."""
import json
import re

FIGHTER = re.compile(r"ward|turret|tibbers|spitter|lasher|plant|walker|maiden|bear|wolf|wolves|golem|treant|spider|eidolon|"
                     r"familiar|zombie|skeleton|serpent|voidling|daisy|boar|hawk|spirit_bear|forge|archer|minion|soldier|"
                     r"brewling|warrior|ghoul|pet|beast|totem_unit|shade|imp|tentacle|horror|hound|"
                     r"炮台|植物|召唤物|宠物|守卫|狼|熊|傀儡|蜘蛛|士兵|亡灵|骷髅", re.I)
ILLUSION = re.compile(r"illusion|image|replica|phantasm|doppel|reflection|clone|decoy|幻象|分身", re.I)  # copies of a hero: their own capability
NOT = re.compile(r"healing|storm|gate|feather|\bsun\b|wall|seed|种子|墙|observer|vision|视野|illusion|幻象|image|replica|decoy|分身|clone|remnant|残焰|barrier|"
                 r"rock|stone|cog|齿轮|mine|雷|trap|陷阱|portal|cloud|pool|zone|field|区域", re.I)
NUM = re.compile(r"attack_damage|^damage|_damage$|dps|伤害|攻击力", re.I)
NUM_NOT = re.compile(r"to_kill|hp_attacks|incoming|_in_|taken|building", re.I)


def fighters(model):
    """-> set of ability keys of this model whose spawn fights"""
    text = json.dumps(model["abilities"], ensure_ascii=False)
    out = set()
    for key, ab in model["abilities"].items():
        for ev in ab.get("events", []):
            for ef in ev.get("do", []):
                if ef.get("type") != "spawn":
                    continue
                name = f'{ef.get("entity", "")} {ef.get("note", "")} {ef.get("desc", "")}'
                ent = str(ef.get("entity", ""))
                if ILLUSION.search(name):
                    continue
                by_num = any(NUM.search(k) and not NUM_NOT.search(k) for k in ef if k not in ("type", "entity", "at", "note", "desc"))
                by_name = bool(FIGHTER.search(name)) and not NOT.search(ent)
                named_dmg = len(ent) > 2 and bool(re.search(r'"type": "damage"[^}]*' + re.escape(ent), text))
                if (by_num or by_name or named_dmg) and not (NOT.search(ent) and not by_num):
                    out.add(key)
    return out

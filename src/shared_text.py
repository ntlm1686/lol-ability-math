"""Ability features read from an English description plus a few fields every MOBA has (range, cooldown, damage
type, passive, ultimate, targets allies). Used for both League of Legends and Dota 2, so the two games are described
by the same rules: League's richer hand-built models are not comparable with what Dota's data offers.

Each rule is a regex over the lower-cased description. Rules were written from game knowledge, not tuned on any
benchmark; benchmark.py / dota.py report how much is lost against League's own models."""
import re

RULES = {  # atom: (regex, Chinese label)
    "cc:stun": (r"\bstun|\bdisabl(e|es|ing) (it|them|the target|enem|the enemy|the unit)|(cannot|can't|unable to) move or attack", "眩晕"),
    "cc:root": (r"\broot|ensnar|entangl|immobiliz|\banchor\w* (\w+ ){0,2}in place|\b(pinn?ed|held|stuck) in place", "禁锢"),
    "cc:slow": (r"(?<!be )(?<!self )(?<!self-)\bslow(s|ed|ing)?\b(?! resist)", "减速"),
    "cc:silence": (r"\bsilenc", "沉默"),
    "cc:disarm": (r"\bdisarm", "缴械"),
    "cc:disable": (r"\b(cannot|can't) (move|act)\b|magical stasis|\btrapp(ing|ed|s)? (all |the |it\b|them|enem|units)|\bbanish(es|ed|ing)? (the |an |a )?(target|enem|unit)|astral prison|\bimprison|\bdisabl(ed|ing) (their|its) (attacks|abilities)", "禁锢 / 放逐类硬控"),
    "cc:hex": (r"\bhex|polymorph|transform\w* (an |the |a )?(target|enemy|enemies)( units?| heroe?s?)? into", "变形"),
    "cc:fear": (r"\bfear(s|ed)?\b|\bterrif(y|ies|ied)|\bflee", "恐惧"),
    "cc:taunt": (r"\btaunt|forc\w* (them |enemies |enemy units )?to attack", "嘲讽"),
    "cc:sleep": (r"\bsleep|\bdrowsy|nightmare", "睡眠"),
    "cc:airborne": (r"knock\w*[ -]?up|airborne|in(to)? the air|\btoss|launch\w* .{0,30}air|\blift\w* (\w+ )?(enem|units|them|the target)", "击飞"),
    "cc:knockback": (r"knock\w*[ -]?back|\bpush\w* (back|away|enem)", "击退"),
    "cc:pull": (r"\bpull(s|ed|ing)?\b|\bdrag(s|ged|ging)?\b|\bgrab\w* (an |the |a )?(enem|target|unit|champion|hero|opponent)|\bhook", "拉拽"),
    "cc:charm": (r"\bcharm", "魅惑"),
    "cc:suppress": (r"suppress", "压制"),
    "damage": (r"\b(deal|deals|dealing|dealt|inflict\w*|nuk\w*)\b(\w+ |\W+){0,6}damage|\bdamag\w* (all |nearby |the )?(enem|target|units)", "伤害"),
    "damage:dot": (r"damage (per second|over time|each second|every second)|\bburns? (enem|the target|them|for)|\bpoison|\bbleed", "持续伤害"),
    "damage:pct_hp": (r"% (of )?(their |its |the target's |the enemy's |target's |enemy's )?(max\w*|current|missing) (health|hp)( as)? damage|damage equal to \d*\s?%|(max\w*|missing|current) health (as )?(\w+ )?damage|% (max\w*|current|missing) health damage", "百分比生命伤害"),
    "execute": (r"\bexecut|below \d+% ?(of )?(health|hp)|health threshold|kills? (the )?(target|enemy|unit)s? (if|when|below|under|with less)", "斩杀"),
    "aoe": (r"\benemies\b|\barea\b|radius|\bnearby\b|\baround\b|\ball enem|\bcone\b|\bline\b|in a path", "范围"),
    "move:dash": (r"\bdash|\bleap|\blunge|\bjump|\bcharg\w* (at|toward|forward|into)|\brush\w* (to|toward|forward)|\bvault|\bpounce|\broll\w* (forward|toward)|\bsurg\w* (forward|toward)|\bcharg\w* (across|through)|\blaunch\w* (him|her|it)self|\btunnel\w* (forward|through)|\bburrow\w* (forward|toward)|\bsoar|\btravel\w* (to|toward) (the )?(target|location)", "冲刺"),
    "move:blink": (r"\bblink|\bteleport", "闪现 / 传送"),
    "heal": (r"\bheal(s|ed|ing)?\b(?! (reduction|amp))|restor\w* (\w+ )?health|regenerat|lifesteal|life steal|\bdrain\w* (health|life)", "回复"),
    "shield": (r"\bshield|\bbarrier|\babsorb\w* (\w+ ){0,3}damage|damage block", "护盾"),
    "stealth": (r"\b(becom\w*|turn\w*|go\w*|gain\w*|grant\w*|render\w*|is|are) (\w+ ){0,3}invisib|\binvisibility\b|camouflag|stealth|shadow walk|\bfades? (out|into)", "隐身"),
    "immune": (r"invulnerab|untargetable|\bbanish", "无敌 / 不可选中"),
    "cc_immune": (r"spell immun|magic immun|debuff immun|unstoppable|immune to (crowd|disable|slow|cc)", "免疫控制"),
    "buff:MS": (r"(bonus|increas\w*|gain\w*|grant\w*) (\w+ ){0,2}move(ment)? speed|move(ment)? speed (bonus|boost)", "加移速"),
    "buff:AS": (r"(bonus|increas\w*|gain\w*|grant\w*) (\w+ ){0,2}attack speed|attack speed (bonus|boost)", "加攻速"),
    "buff:AD": (r"bonus (attack )?damage|increas\w* (\w+ )?attack damage|bonus (base )?damage to (his|her|their|its) attacks", "加攻击力"),
    "buff:armor": (r"(bonus|increas\w*|gain\w*|grant\w*) (\w+ ){0,2}(armor|resistanc)", "加护甲 / 抗性"),
    "debuff:armor": (r"(reduc\w*|lower\w*|shred\w*|minus|negative) (\w+ ){0,3}(armor|resistanc)|(armor|resistance) reduction", "削护甲 / 抗性"),
    "crit": (r"critical|\bcrit\b", "暴击"),
    "evasion": (r"\bevasion|\bevade|\bdodg", "闪避"),
    "tough": (r"damage reduction|reduc\w* (the )?(incoming )?damage (taken|received)|takes? (\d+% )?less damage", "减伤"),
    "summon": (r"\bsummon|\bward\b|\bspawn|\bcreates? (a |an |\d+ )?\w*\s?(unit|clone|minion|turret|spider|wolf|wolves|zombie|ghoul|serpent|eidolon|familiar|treant|golem|spirit|totem|plant|mushroom|bear|boar|hawk)|\bplant\w* ", "召唤 / 放置物"),
    "clone": (r"\b(creat\w*|conjur\w*|summon\w*|spawn\w*|produc\w*|generat\w*|leav\w*|send\w*) (\w+ ){0,4}(illusions?|images?|replicas?|clones?)\b|\bclone|\bdecoy|\bcopy of (him|her|them)|mirror image|\bimages? of", "分身 / 幻象"),
    "clone:with": (r"\b(his|her|its|their|and) illusions?\b|\billusions? (of|created|he|she)\b|\b(his|her|their) (images|clones|copies)\b", "和幻象配合"),
    "global": (r"\bglobal|anywhere on the map|entire map|all enemy (heroes|champions)|any (allied |enemy )?(hero|champion)s? on the map", "全图"),
    "reveal": (r"\breveal|true sight|grants? vision|\bvision of", "显形 / 视野"),
    "on_attack": (r"(next|each|every|basic) attacks?|\bon[- ]hit|attacks? (deal|apply|against)|\bwhen \w+ attacks?", "普攻相关"),
    "reset": (r"\breset|\brefresh", "刷新冷却"),
    "mana": (r"mana burn|burns? (\w+ )?mana|drain\w* (\w+ )?mana|reduc\w* (\w+ )?mana|steal\w* mana", "烧蓝"),
    "dispel": (r"\bdispel|\bpurge|\bcleans|remov\w* (\w+ )?(debuff|negative|disable)", "驱散 / 净化"),
    "terrain": (r"terrain|\bwall\b|\bfissure|impassable|\btrees?\b|\bpillar", "地形"),
    "ally": (r"\ball(y|ies|ied)\b|teammate|friendly", "帮助队友"),
    "self_buff": (r"(\w+ )?(gains?|grants? (him|her|them)self|empower\w*|enhanc\w*) ", "强化自己"),
    "channel": (r"\bchannel", "引导"),
    "charges": (r"\bcharges?\b|\bstacks?\b", "充能 / 叠层"),
    "on_kill": (r"\b(kill(s|ed|ing)?|takedowns?|dies|slain)\b|\b(on|upon|after) (his |her |its |their |the target's )?death\b", "击杀 / 死亡触发"),
    "toggle": (r"\btoggl", "开关"),
    "form": (r"\bform\b|transform\w* (into|him|her|them)|\bstance", "切换形态"),
    "swap": (r"\bswap|switch\w* places", "换位"),
    "return": (r"\breturn\w* to|\brecast|reactivat|activate again|cast again|second cast", "可再次施放"),
}
HARD = ("cc:stun", "cc:disable", "cc:hex", "cc:fear", "cc:taunt", "cc:sleep", "cc:airborne", "cc:charm", "cc:suppress")
ZH = {a: z for a, (_, z) in RULES.items()} | {
    "cc:hard": "硬控", "cc:hard@area": "范围硬控", "damage@area": "范围伤害", "damage@one": "单体伤害", "move": "自身位移",
    "kind:passive": "被动", "slot:ultimate": "大招", "dtype:magic": "法术伤害", "dtype:physical": "物理伤害", "dtype:true": "真实 / 纯粹伤害",
    "range:melee": "近身", "range:short": "短射程", "range:mid": "中射程", "range:long": "远射程", "range:global": "超远 / 全图",
    "cd:short": "冷却短", "cd:mid": "冷却中", "cd:long": "冷却长", "target:ally": "可对队友放", "target:self": "对自己 / 无目标",
    "target:unit": "指向单位", "target:point": "指向地点"}


def range_bucket(r):
    if r is None:
        return None
    return "melee" if r < 350 else "short" if r < 750 else "mid" if r < 1300 else "long" if r < 3000 else "global"


def atoms(text, *, passive=False, ult=False, rng=None, cd=None, dtype=None, target=None, deals=None, extra=None):
    """-> set of shared atom names for one ability. deals: whether the data says the ability does damage (a damage
    type or damage numbers); None = unknown, then the description decides"""
    t = " " + re.sub(r"\s+", " ", (text or "").lower()) + " "
    A = {a for a, (rx, _) in RULES.items() if re.search(rx, t)} | set(extra or ())
    if deals:
        A.add("damage")
    if A & set(HARD):
        A.add("cc:hard")
        if "aoe" in A:
            A.add("cc:hard@area")
    if "damage" in A:
        A.add("damage@area" if "aoe" in A else "damage@one")
    if A & {"move:dash", "move:blink"}:
        A.add("move")
    if passive:
        A.add("kind:passive")
    if ult:
        A.add("slot:ultimate")
    if dtype:
        A.add(f"dtype:{dtype}")
    b = range_bucket(rng)
    if b and not passive:
        A.add(f"range:{b}")
    if cd and not passive:
        A.add("cd:short" if cd < 8 else "cd:mid" if cd < 30 else "cd:long")
    if target:
        A.add(f"target:{target}")
    return A


def first(v):
    """first number of a value that may be a list, a number or a string such as '12/10/8' or '[600, 700]'"""
    if isinstance(v, list):
        v = v[0] if v else None
    if v is None:
        return None
    m = re.search(r"-?\d+(\.\d+)?", str(v))
    return float(m.group(0)) if m else None


def last(v):
    if isinstance(v, list):
        v = v[-1] if v else None
    if v is None:
        return None
    m = re.findall(r"-?\d+(?:\.\d+)?", str(v))
    return float(m[-1]) if m else None

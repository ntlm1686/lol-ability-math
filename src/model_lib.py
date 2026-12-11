"""Ability models: validation against the source data, and a small event simulator.

A model file (models/<Champion>.json) describes each ability as a little program:
  cast     how it is cast (targeting, range, cast time, cost, cooldown per rank)
  state    named things that persist: stacks, marks, timers, accumulators, spawned entities
  events   [{when, if, do:[effects]}]  -- what happens, when, under which condition
Amounts are expressions: "[80,120,160,200,240] + 1.0 * bAD". A list is indexed by the ability's rank.
"""
import ast
import re
import heapq
import json
import math
import operator
from pathlib import Path

WHEN = {"always", "cast", "after", "recast", "hit", "attack_hit", "tick", "expire", "kill", "damage_dealt",
        "ability_hit", "state_max", "damage_taken", "custom",
        "attacked", "ability_cast"}  # Dota models: the hero is attacked; the hero casts any of its abilities
EFFECTS = {
    "damage": {"dtype", "to", "amount"}, "heal": {"to", "amount"}, "shield": {"to", "amount"},
    "cc": {"kind", "to", "duration"}, "move": {"kind", "who"}, "status": {"kind", "to"},
    "buff": {"stat", "to", "amount"}, "state": {"op", "name"}, "spawn": {"entity", "at"},
    "cooldown": {"op", "ability", "amount"}, "resource": {"op", "resource", "amount"},
    "lock": {"what", "duration"}, "vision": {"duration"}, "attack_reset": set(), "special": {"desc"},
}
CC_KINDS = {"slow", "stun", "root", "airborne", "suppress", "charm", "fear", "taunt", "sleep", "silence", "blind",
            "disarm", "ground", "polymorph", "knockdown", "nearsight"}
STATE_KINDS = {"stack", "mark", "timer", "flag", "buff", "accumulator", "entity"}
STATS = {"AD", "bAD", "AP", "HP", "bHP", "cur_hp", "missing_hp", "hp_pct", "armor", "b_armor", "MR", "b_MR",
         "mana", "max_mana", "b_mana", "AS", "b_AS", "MS", "b_MS", "crit", "lethality", "ability_haste",
         "level", "rank", "armor_pen_pct",
         "t_max_hp", "t_cur_hp", "t_missing_hp", "t_hp_pct", "t_bHP", "t_armor", "t_MR", "t_AP", "t_AD", "t_MS",
         "dmg", "dmg_type",
         # Dota 2 models (models_dota/): attributes, the primary attribute's value, spell amplification, target mana
         "STR", "AGI", "INT", "b_STR", "b_AGI", "b_INT", "primary", "spell_amp", "t_mana", "t_max_mana", "t_STR", "t_INT"}
FUNCS = {"min", "max", "lerp_level", "by_level", "per_level", "floor"}
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
       ast.Eq: operator.eq, ast.NotEq: operator.ne}
# targets the single simulated enemy stands in for
PRIMARY = {"target", "first_hit", "enemies_in_area", "enemies_in_ring", "enemies_in_cone", "enemies_hit"}
# Selectors are free text. Besides the standard names above, the one target dummy is hit by anything aimed at
# enemies in general ("enemies_in_inner", "all_enemy_champions", "first_champion_hit"), but not by what is meant
# for somebody else ("others_hit", "enemies_near_target", "bounce_target", minions, turrets, the attacker).
# Before this rule 23 abilities, Sett's and Karthus's ultimates among them, dealt no damage in the simulator.
_SECONDARY = re.compile(r"other|additional|near_target|around_target|behind|bounce|second|chain|minion|monster|turret|ally|attacker|source|newly|not_already|nearby|with_|其他|连锁")


def hits_primary(to):
    return to in PRIMARY or (isinstance(to, str) and bool(re.search(r"enem|champion|敌", to)) and not _SECONDARY.search(to))


def names_and_numbers(expr):
    """-> (set of names, list of list-literals, list of numeric constants) used in an expression"""
    tree = ast.parse(str(expr), mode="eval")
    names, lists, nums = set(), [], []
    skip = set()  # by_level([[level, value], ...]): the pairs are not rank lists, the levels are not ability numbers
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "by_level" and n.args and isinstance(n.args[0], ast.List):
            for pair in n.args[0].elts:
                if isinstance(pair, ast.List) and pair.elts:
                    skip.update((id(pair), id(pair.elts[0])))
    for n in ast.walk(tree):
        if id(n) in skip:
            continue
        if isinstance(n, ast.Name):
            names.add(n.id)
        elif isinstance(n, ast.List) and n.elts and all(isinstance(e, ast.Constant) or (isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub)
                                                                    and isinstance(e.operand, ast.Constant)) for e in n.elts):
            lists.append([e.value if isinstance(e, ast.Constant) else -e.operand.value for e in n.elts])
        elif isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            nums.append(n.value)
    return names, lists, nums


def evaluate(expr, ctx):
    def ev(n, raw=False):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            return ctx.get(n.id, 0)
        if isinstance(n, ast.List):
            vals = [ev(e, True) for e in n.elts]
            return vals if raw else vals[min(int(ctx.get("rank", 1)), len(vals)) - 1]
        if isinstance(n, ast.BinOp):
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp):
            return (not ev(n.operand)) if isinstance(n.op, ast.Not) else -ev(n.operand)
        if isinstance(n, ast.BoolOp):
            vals = [ev(v) for v in n.values]
            return all(vals) if isinstance(n.op, ast.And) else any(vals)
        if isinstance(n, ast.Compare):
            return OPS[type(n.ops[0])](ev(n.left), ev(n.comparators[0]))
        if isinstance(n, ast.IfExp):
            return ev(n.body) if ev(n.test) else ev(n.orelse)
        if isinstance(n, ast.Call):
            f = n.func.id
            if f == "per_level":  # one value per champion level 1..18
                table = ev(n.args[0], True)
                return table[min(int(ctx.get("level", 1)), len(table)) - 1]
            if f == "by_level":  # stepped by champion level: [[level, value], ...]
                table = ev(n.args[0], True)
                return [v for lv, v in table if ctx.get("level", 1) >= lv][-1]
            a = [ev(x) for x in n.args]
            if f == "lerp_level":  # linear from level 1 to 18
                return a[0] + (a[1] - a[0]) * (ctx.get("level", 1) - 1) / 17
            return {"min": min, "max": max, "floor": math.floor}[f](*a)
        raise ValueError(f"unsupported expression: {ast.dump(n)}")
    return ev(ast.parse(str(expr), mode="eval"))


def iter_effects(ab):
    for ev in ab.get("events", []):
        for ef in ev.get("do", []):
            yield ev, ef


class Loose(str):
    """a duration/distance written as text: checked when it parses, otherwise only reported as descriptive"""


TIME_FIELDS = {"duration", "t", "every", "state"}  # where a duration may legitimately be written


def expressions(ab, states=None):
    """-> [(expression, field)] for every place of an ability that holds a number or a formula"""
    out = []
    c = ab.get("cast", {})
    out += [(c.get("cooldown"), "cooldown"), ((c.get("cost") or {}).get("amount"), "cost")]
    for ev in ab.get("events", []):
        out += [(ev.get("if"), "if"), (ev.get("t"), "t"), (ev.get("every"), "every")]
        for ef in ev.get("do", []):
            # the amount of a state effect is often a duration (a timer being set), so it counts as a time field too
            out += [(ef.get("amount"), "state" if ef.get("type") == "state" else "amount"), (ef.get("strength"), "amount")]
            for k in ("duration", "distance"):
                if isinstance(ef.get(k), str):
                    out.append((Loose(ef[k]), k))
                elif isinstance(ef.get(k), (int, float)):
                    out.append((ef[k], k))
    for st in (states or {}).values():  # declared states: how long they last, how high they stack
        out += [(st.get("duration"), "state"), (st.get("max"), "state")]
    return [(e, f) for e, f in out if e is not None and not isinstance(e, bool)]


UNIT_NAMES = [  # unit text of a source number -> the stats its formula has to mention
    ("bonus ad", {"bAD"}), ("bonus attack damage", {"bAD"}), (" ad", {"AD", "bAD", "t_AD"}), ("attack damage", {"AD", "bAD", "t_AD"}),
    (" ap", {"AP", "t_AP"}), ("ability power", {"AP", "t_AP"}),
    ("health", {"HP", "bHP", "cur_hp", "missing_hp", "hp_pct", "t_max_hp", "t_cur_hp", "t_missing_hp", "t_hp_pct", "t_bHP"}),
    ("mana", {"mana", "max_mana", "b_mana"}), ("armor", {"armor", "b_armor", "t_armor"}),
    ("magic resist", {"MR", "b_MR", "t_MR"}),
]


def unit_names(unit):
    u = " " + unit.lower()
    return next((names for key, names in UNIT_NAMES if key in u), None)


def validate(model, source=None, patch=None):
    """-> (errors, report). source = Meraki champion dict, patch = Data Dragon champion dict (both optional)."""
    errors, report = [], {"warnings": [], "abilities": 0, "effects": 0, "special": 0, "assumptions": 0, "numbers": 0,
                          "numbers_matched": 0, "numbers_derived": 0, "numbers_missing": []}
    states = model.get("state", {})
    for name, st in states.items():
        if st.get("kind") not in STATE_KINDS:
            errors.append(f"state {name}: unknown kind {st.get('kind')}")
    for need in "PQWER":
        if need not in model["abilities"]:
            errors.append(f"missing ability {need}")
    if source:
        for sl, forms in source["abilities"].items():
            for i in range(1, len(forms)):
                if f"{sl}{i + 1}" not in model["abilities"]:
                    report["warnings"].append(f"source has a form {i + 1} of {sl} ({forms[i]['name']}) with no model key {sl}{i + 1}")
    for key, ab in model["abilities"].items():
        slot, form = key[0], (int(key[1:]) - 1 if len(key) > 1 else 0)  # "Q2" = second form of Q
        report["abilities"] += 1
        report["assumptions"] += len(ab.get("assumptions", []))
        known = STATS | FUNCS | set(states) | set(ab.get("inputs", {}))
        rank_n = ab.get("max_rank")
        for ev in ab.get("events", []):
            if ev.get("when") == "custom" and not ev.get("desc"):
                errors.append(f"{key}: custom trigger needs a desc")
            if ev.get("when") == "custom":
                report["special"] += 1
            if ev.get("when") not in WHEN:
                errors.append(f"{key}: unknown trigger {ev.get('when')}")
            if ev.get("when") in ("tick", "expire", "state_max") and ev.get("state") not in states:
                errors.append(f"{key}: {ev.get('when')} refers to unknown state {ev.get('state')}")
        for ev, ef in iter_effects(ab):
            report["effects"] += 1
            t = ef.get("type")
            if t not in EFFECTS:
                errors.append(f"{key}: unknown effect type {t}")
                continue
            if t == "special":
                report["special"] += 1
            missing = EFFECTS[t] - set(ef)
            if missing:
                errors.append(f"{key}: {t} effect lacks {sorted(missing)}")
            if t == "cc" and ef.get("kind") not in CC_KINDS:
                errors.append(f"{key}: unknown cc kind {ef.get('kind')}")
            if t == "state" and ef.get("name") not in states:
                errors.append(f"{key}: state effect on undeclared state {ef.get('name')}")
        lists, pool = [], []  # pool: (field, names, numbers) of every expression, to check constants in context
        for e, field in expressions(ab, states):
            try:
                n, l, k = names_and_numbers(e)
            except SyntaxError as x:
                if isinstance(e, Loose):
                    report["descriptive"] = report.get("descriptive", 0) + 1
                    report["warnings"].append(f"{key}: 文字描述的持续时间/距离：{e}")
                else:
                    errors.append(f"{key}: cannot parse {e!r}: {x}")
                continue
            lists += l
            pool.append((field, n, {round(float(x), 6) for x in k}))
            for unknown in n - known:
                if isinstance(e, Loose):
                    report["descriptive"] = report.get("descriptive", 0) + 1
                    report["warnings"].append(f"{key}: 文字描述的持续时间/距离：{e}")
                    break
                errors.append(f"{key}: unknown name {unknown!r} in {e!r}")
            for lst in l:
                if rank_n and len(lst) not in (rank_n, 18):
                    errors.append(f"{key}: list {lst} has {len(lst)} values, ability has {rank_n} ranks")
        same = lambda a, b: len(a) == len(b) and all(abs(x - y) < 1e-6 for x, y in zip(a, b))

        def constant_found(v, attribute, unit):
            """a single number counts only where it belongs: next to the stat its unit names, or (a duration) in a time field"""
            want, timed = unit_names(unit), "duration" in attribute.lower()
            for field, names_, numbers in pool:
                if round(v, 6) not in numbers and round(v / 100, 6) not in numbers:
                    continue
                if want:  # a declared input may stand in for the stat ("health lost in the past 4 seconds")
                    if names_ & (want | set(ab.get("inputs", {}))):
                        return True
                elif not timed or field in TIME_FIELDS:
                    return True
            return False

        # every number the source gives for this ability must appear in the model (or be declared as derived)
        if source and len(source["abilities"].get(slot, [])) > form:
            derived = ab.get("derived", {})
            for eff in source["abilities"][slot][form]["effects"]:
                for lv in eff["leveling"]:
                    for mod in lv["modifiers"]:
                        vals = [float(v) for v in mod["values"]]
                        report["numbers"] += 1
                        label = f"{key} {lv['attribute']} = {'/'.join(f'{v:g}' for v in vals[:5])}{mod['units'][0]}"
                        if len(set(vals)) > 1 and any(same(vals, l) or same([v / 100 for v in vals], l) for l in lists):
                            report["numbers_matched"] += 1
                        elif len(set(vals)) == 1 and constant_found(vals[0], lv["attribute"], mod["units"][0]):
                            report["numbers_matched"] += 1
                        elif lv["attribute"] in derived:
                            report["numbers_derived"] += 1
                        else:
                            report["numbers_missing"].append(label)
        # cooldown and cost must equal the current patch
        if patch and slot != "P" and form == 0 and "cast" in ab:
            sp = patch["spells"]["QWER".index(slot)]
            for what, want in (("cooldown", sp["cooldown"]), ("cost", sp["cost"])):
                expr = ab["cast"].get("cooldown") if what == "cooldown" else (ab["cast"].get("cost") or {}).get("amount")
                try:
                    _, got, single = names_and_numbers(expr) if expr is not None else (0, [], [])
                    if not got and len(single) == 1:  # one number for every rank
                        got = [single * len(want)]
                except SyntaxError:
                    got = []
                if not got or not same([float(x) for x in got[0]], [float(x) for x in want]):
                    report["warnings"].append(f"{slot}: {what} {expr} differs from current patch {want}")
    return errors, report


class Sim:
    """One attacker, one target dummy. Everything that is cast is assumed to land."""

    def __init__(self, model, stats, target, ranks, inputs=None):
        self.m, self.s, self.t, self.ranks = model, dict(stats), dict(target), ranks
        self.inputs = inputs or {}
        self.s.setdefault("armor_pen_pct", 0)
        self.t["hp"] = self.t["max_hp"]
        self.now, self.q, self.seq, self.states, self.log, self.depth = 0.0, [], 0, {}, [], 0
        self.total, self.last_cast, self.buffs = 0.0, {}, {}
        self.ticked = set()
        for slot, ab in model["abilities"].items():  # permanent passives
            for ev in ab.get("events", []):
                if ev["when"] == "always" and self.ranks.get(slot, 1) > 0:
                    for ef in ev["do"]:
                        if ef["type"] == "buff":
                            self.s[ef["stat"]] = self.s.get(ef["stat"], 0) + evaluate(ef["amount"], self.ctx(slot))

    def ctx(self, slot, extra=None):
        c = dict(self.s)
        c.update(rank=self.ranks.get(slot, 1), t_max_hp=self.t["max_hp"], t_cur_hp=self.t["hp"],
                 t_missing_hp=self.t["max_hp"] - self.t["hp"], t_hp_pct=self.t["hp"] / self.t["max_hp"],
                 t_armor=self.t["armor"], t_MR=self.t["MR"],
                 **{k: self.t[k] for k in ("t_mana", "t_max_mana", "t_STR", "t_INT") if k in self.t})
        c.update({k: 0 for k in self.m.get("state", {})})
        c.update({k: v["value"] for k, v in self.states.items()})
        c.update(self.inputs)
        c.update(extra or {})
        return c

    def num(self, v, slot=None, extra=None):
        """a duration / delay / interval: a number, or an expression; free text that cannot be computed counts as 0"""
        if isinstance(v, (int, float)):
            return v
        try:
            return float(evaluate(v, self.ctx(slot, extra)))
        except Exception:
            return 0

    def at(self, time, fn):
        self.seq += 1
        heapq.heappush(self.q, (time, self.seq, fn))

    def say(self, text):
        self.log.append(f"{self.now:6.2f}s  {text}")

    def fire(self, when, slot=None, extra=None, state=None):
        for s, ab in self.m["abilities"].items():
            if slot and s != slot:
                continue
            for ev in ab.get("events", []):
                if ev["when"] != when or (state and ev.get("state") != state):
                    continue
                self.run_event(s, ev, extra)

    def run_event(self, slot, ev, extra=None):
        if "if" in ev and not evaluate(ev["if"], self.ctx(slot, extra)):
            return
        for ef in ev["do"]:
            self.apply(slot, ef, extra)

    def set_state(self, name, value, duration=None):
        d = self.m["state"][name]
        was = self.states.get(name)
        ver = (was["ver"] + 1) if was else 1
        self.states[name] = {"value": value, "ver": ver}
        dur = duration if duration else self.num(d.get("duration"))
        if dur:
            self.at(self.now + dur + 1e-6, lambda: self.expire(name, ver))
        if not was:
            for s, ab in self.m["abilities"].items():
                for ev in ab.get("events", []):
                    if ev["when"] == "tick" and ev["state"] == name and self.num(ev.get("every"), s) > 0:
                        self.at(self.now + self.num(ev["every"], s), lambda s=s, ev=ev: self.tick(s, ev))
        if d.get("max") and value >= d["max"] and (not was or was["value"] < d["max"]):
            self.say(f"{name} 达到上限 {d['max']}")
            self.fire("state_max", state=name)

    def expire(self, name, ver):
        if name in self.states and self.states[name]["ver"] == ver:
            del self.states[name]
            self.say(f"{name} 结束")
            self.fire("expire", state=name)

    def tick(self, slot, ev):
        if ev["state"] in self.states:
            # a tick has the same right to a condition as any event (Aurelion Sol's execute only below a health threshold),
            # and "once per target" means the one dummy is hit by it once per activation (Lissandra's ice field)
            once = "once" in str(ev.get("limit", ""))
            key = (id(ev), self.states[ev["state"]].get("ver"))
            if not ("if" in ev and not evaluate(ev["if"], self.ctx(slot))) and not (once and key in self.ticked):
                self.ticked.add(key)
                for ef in ev["do"]:
                    self.apply(slot, ef, None)
            self.at(self.now + self.num(ev["every"], slot), lambda: self.tick(slot, ev))

    def damage(self, slot, pre, dtype, label, proc=True):
        if dtype == "physical":
            post = pre * 100 / (100 + self.t["armor"] * (1 - self.s["armor_pen_pct"]))
        elif dtype == "magic":
            post = pre * 100 / (100 + self.t["MR"])
        else:
            post = pre
        self.t["hp"] -= post
        self.total += post
        zh = {"physical": "物理", "magic": "魔法", "true": "真实"}[dtype]
        self.say(f"{label}：{zh}伤害 {pre:.0f}（减免后 {post:.0f}），目标剩余 {max(self.t['hp'], 0):.0f}")
        if proc and self.depth == 0:
            self.depth = 1
            self.fire("damage_dealt", extra={"dmg": pre, "dmg_type": dtype})
            self.depth = 0

    def apply(self, slot, ef, extra):
        t, c = ef["type"], self.ctx(slot, extra)
        name = self.m["abilities"][slot]["name"]
        if t == "damage":
            if hits_primary(ef["to"]):
                self.damage(slot, evaluate(ef["amount"], c), ef["dtype"], f"{slot} {name}", not ef.get("no_proc"))
        elif t == "state":
            n, op = ef["name"], ef["op"]
            amt = evaluate(ef["amount"], c) if "amount" in ef else 1
            if op == "set":  # an effect-level duration (one that changes with rank) overrides the declared one
                self.set_state(n, amt, self.num(ef["duration"], slot, extra) if ef.get("duration") is not None else None)
            elif op == "add":
                cur = self.states.get(n, {"value": 0})["value"]
                self.set_state(n, min(cur + amt, self.m["state"][n].get("max", 1e9)))
            elif op == "accumulate" and n in self.states:
                self.states[n]["value"] += amt
            elif op == "clear":
                self.states.pop(n, None)
            if op != "accumulate" and self.m["state"][n]["kind"] in ("stack", "mark", "buff"):
                self.say(f"{n} = {self.states.get(n, {'value': 0})['value']:g}")
        elif t == "buff":
            amt, key = evaluate(ef["amount"], c), (slot, ef["stat"])
            stats = ["AD", "bAD"] if ef["stat"] == "AD" else [ef["stat"]]
            for st in stats:
                self.s[st] = self.s.get(st, 0) - self.buffs.get(key, (0, 0))[0] + amt
            ver = self.buffs.get(key, (0, 0))[1] + 1
            self.buffs[key] = (amt, ver)
            dur = self.num(ef.get("duration"), slot, extra)
            self.say(f"{ef['stat']} +{amt:g}" + (f"，持续 {dur:g} 秒" if dur else ""))
            if dur:
                def revert(key=key, ver=ver, stats=stats):
                    if self.buffs.get(key, (0, 0))[1] == ver:
                        amt = self.buffs.pop(key)[0]
                        for st in stats:
                            self.s[st] -= amt
                self.at(self.now + dur, revert)
        elif t == "heal":
            self.say(f"{slot} {name}：回复 {evaluate(ef['amount'], c):.0f}")
        elif t == "cc":
            strength = f" {evaluate(ef['strength'], c) * 100:g}%" if "strength" in ef else ""
            self.say(f"{slot} {name}：{ef['kind']}{strength}，{self.num(ef['duration'], slot, extra):g} 秒")
        elif t in ("move", "status", "spawn"):
            self.say(f"{slot} {name}：{t} {ef.get('kind') or ef.get('entity')}")

    def act(self, action):
        if action == "AA":
            self.damage("AA", self.s["AD"], "physical", "普攻")
            self.fire("attack_hit")
            return
        slot, recast = action.rstrip("+"), action.endswith("+")  # "R+" = recast R
        ab = self.m["abilities"][slot]
        if recast:
            self.say(f"再次施放 {slot}")
            self.fire("recast", slot)
            return
        cd = self.num(ab.get("cast", {}).get("cooldown"), slot)  # an ability with no cast block (a passive in a QWER slot) has none
        if slot in self.last_cast and self.now - self.last_cast[slot] < cd - 1e-9:
            self.say(f"！{slot} 还在冷却（{cd:g} 秒），这次施放不合法")
        self.last_cast[slot] = self.now
        self.say(f"施放 {slot} {ab['name']}")
        self.fire("cast", slot)
        for ev in ab["events"]:
            if ev["when"] in ("after", "hit"):
                if self.num(ev.get("t"), slot) > 0:
                    self.at(self.now + self.num(ev["t"], slot), lambda ev=ev: self.run_event(slot, ev))
                else:
                    self.run_event(slot, ev)

    def run(self, script, until=None):
        for time, action in script:
            self.at(time, lambda a=action: self.act(a))
        while self.q and (until is None or self.q[0][0] <= until):
            self.now, _, fn = heapq.heappop(self.q)
            fn()
        return self.total


def load(path):
    return json.load(open(Path(path), encoding="utf-8"))

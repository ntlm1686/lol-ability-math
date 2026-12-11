# Ability model format

One file per champion: `models/<DataDragonId>.json` (e.g. `MonkeyKing.json`, `Zed.json`).
Worked examples: `models/Zed.json`, `models/Darius.json`. Read both before writing one.

A model describes each ability as a small program: how it is cast, what persistent state it uses,
and a list of events (when → condition → effects). Every number the source gives must appear in the model.

```json
{
 "champion": "Zed",
 "state": { "<name>": {"kind": "...", "on": "self|target", "max": 5, "duration": 5, "desc": "中文说明"} },
 "abilities": { "P": {...}, "Q": {...}, "W": {...}, "E": {...}, "R": {...} }
}
```

## Ability keys

`P Q W E R` are required. A champion whose source lists several forms of one slot (Nidalee, Jayce, Elise,
Gnar, Aphelios…) gets extra keys `Q2`, `W2`, … in the same order the dump prints them (`## Q2 Takedown`).

## Ability fields

| field | meaning |
|---|---|
| `name` | English name exactly as in the source |
| `kind` | `passive`, `active`, `toggle`, `channel`, `charged` |
| `max_rank` | 5 for most basics, 3 for most ultimates; omit for passives |
| `cast` | actives only: `targeting` (`unit`, `direction`, `location`, `self`, `self_area`, `vector`, `auto`), plus whatever of `range`, `radius`, `inner_radius`, `width`, `angle`, `speed`, `cast_time` the source gives, `cost: {"resource": "mana|energy|health|fury|none|…", "amount": "<expr>"}`, `cooldown: "<expr>"`, optional `charges: {"max": n, "recharge": "<expr>"}` |
| `events` | list of events, see below |
| `inputs` | `{name: "中文说明"}` — situational quantities the ability depends on that are not stats (targets hit, distance travelled, charge time…) |
| `mimicked_by` | state names of entities that repeat this ability |
| `derived` | `{"<source attribute name>": "中文: how it follows from numbers already in the model"}` for source numbers that are redundant (totals, per-stack values, maxima) |
| `assumptions` | list of Chinese sentences: everything you filled in that the source does not state, and everything in the source you left unmodelled |

`cooldown` and `cost.amount` must be the **current patch** values printed as `cd(patch)=` / `cost(patch)=`
by the dump (as a list literal, e.g. `"[9, 7.75, 6.5, 5.25, 4]"`). If the wiki value differs, use the patch value and
say so in `assumptions`. If the patch value is clearly not a real cooldown (0 for ammo abilities etc.), use what is right
and say so in `assumptions`; the checker then prints a reminder, which is fine.

## State

`kind`: `stack` (counted, has `max`), `mark` (on a target), `timer`, `flag`, `buff`, `accumulator`, `entity` (shadow, pet, trap, wall…).
`duration` in seconds or `null` if the source does not say. State names are usable as variables in expressions
(value while active, 0 otherwise).

## Events

`{"when": <trigger>, "if": "<expr>", "t": seconds, "state": "<name>", "do": [effects]}`

| `when` | fires |
|---|---|
| `always` | permanently while the ability is learned (passive stats) |
| `cast` | at cast start |
| `after` | `t` seconds after cast start |
| `hit` | when the ability lands; `t` = delay from cast start (cast time, wind-up) |
| `recast` | when cast again (also: toggle off, second/third cast, release of a charge) |
| `attack_hit` | a basic attack lands |
| `ability_hit` | any of the champion's abilities lands |
| `damage_dealt` | the champion deals damage; variables `dmg`, `dmg_type` |
| `damage_taken` | the champion takes damage; variable `dmg` |
| `tick` | every `every` seconds while state `state` is active |
| `expire` | state `state` runs out |
| `state_max` | state `state` reaches its `max` |
| `kill` | the target dies / takedown |
| `custom` | anything else; needs `"desc": "中文"` (counts against the model, use sparingly) |

Optional on any event: `window: [from, to]` (seconds after cast), `limit` (`once_per_cast`, `once_per_target`…).

## Effects

| `type` | required fields | notes |
|---|---|---|
| `damage` | `dtype` (`physical`, `magic`, `true`), `to`, `amount` | `"no_proc": true` if it does not trigger on-damage effects |
| `heal`, `shield` | `to`, `amount` | optional `duration` |
| `cc` | `kind`, `to`, `duration` | kinds: slow stun root airborne suppress charm fear taunt sleep silence blind disarm ground polymorph knockdown nearsight; `strength` expr for slows; `duration` may be an expr string or `null` if unknown |
| `move` | `kind` (`dash`, `blink`, `swap`, `pull`, `knockback`, `knockup`), `who` | plus `to`, `distance`, `duration`, `speed` as known |
| `status` | `kind` (`untargetable`, `invulnerable`, `stealth`, `camouflage`, `ghost`, `unstoppable`, `spell_shield`, `revealed`, `damage_reduction`…), `to` | plus `duration`, `amount` |
| `buff` | `stat`, `to`, `amount` | stats: `AD AP AS MS armor MR HP attack_range armor_pen_pct magic_pen_pct lifesteal omnivamp tenacity crit ability_haste`…; a negative amount is a debuff; optional `duration` |
| `state` | `op` (`set`, `add`, `accumulate`, `clear`), `name` | optional `amount` |
| `spawn` | `entity`, `at` | |
| `cooldown` | `op` (`reduce`, `reduce_pct`, `reset`, `set`), `ability`, `amount` | |
| `resource` | `op` (`restore`, `refund`, `spend`), `resource`, `amount` | |
| `lock` | `what` (list), `duration` | things the champion cannot do meanwhile |
| `vision` | `duration` | |
| `attack_reset` | — | |
| `special` | `desc` (中文) | last resort for mechanics the vocabulary cannot express |

`to` / `who` are free text selectors; prefer: `self`, `target`, `first_hit`, `others_hit`, `enemies_hit`,
`enemies_in_area`, `enemies_in_ring`, `enemies_in_inner`, `enemies_in_cone`, `allies_in_area`, `ally`, `all_enemy_champions`.

## Expressions

Strings in Python expression syntax: `+ - * /`, comparisons, `and or not`, `a if cond else b`.

- A list literal is indexed by the ability's rank: `"[80, 120, 160, 200, 240] + 1.0 * bAD"`. Its length must equal `max_rank`.
- Ratios are fractions: 60% AP is `0.6 * AP`; a 40% slow is `0.4`.
- Functions: `min`, `max`, `floor`, `lerp_level(a, b)` (linear, level 1→18), `by_level([[1, 0.06], [7, 0.08], [17, 0.10]])` (steps),
  `per_level([v1, …, v18])` (one value per level).
- Variables — own stats: `AD bAD AP HP bHP cur_hp missing_hp hp_pct armor b_armor MR b_MR mana max_mana b_mana AS b_AS MS b_MS crit lethality ability_haste level`;
  target: `t_max_hp t_cur_hp t_missing_hp t_hp_pct t_bHP t_armor t_MR t_AP t_AD t_MS`; in `damage_dealt`/`damage_taken`: `dmg`, `dmg_type`;
  plus the champion's state names and the ability's `inputs`. Any other name is an error.
- Source text like `13 : 30 (based on level)` is a level scaling: use `lerp_level(13, 30)` and record the assumption that it is linear.
- Durations and delays are plain numbers (or expression strings where they scale).

## Accuracy rules

1. Model what the source text says. Do not add numbers from memory; if you must fill a gap, list it in `assumptions`.
2. Every leveling line (`* Attribute = …`) in the dump must appear in an expression of that ability, or be explained in `derived`.
   A single number (the same at every rank) only counts where it belongs: a ratio such as `60% AP` must sit in an expression that mentions that stat (or a declared input), and a `… Duration` must sit in a `duration`, `t`, `every`, a state's `duration`, or the amount of a `state` effect.
3. Prefer real events/effects over `special`/`custom`. Use those only when the vocabulary truly cannot express the mechanic.
4. Interactions with minions/monsters/structures may be left out, but say so in `assumptions`.
5. All `desc`, `inputs`, `derived` and `assumptions` text is written in Chinese.

## Commands (run from the project root)

```
PYTHONUTF8=1 .venv/Scripts/python src/dump_source.py data/raw <Champion> [...]     # source text + every number
PYTHONUTF8=1 .venv/Scripts/python src/check_models.py data/raw models <Champion> [...]   # validate
```

A model is done when the checker prints `错误 0` and `缺 0` for it. `提醒` lines are acceptable only if `assumptions` explains them.

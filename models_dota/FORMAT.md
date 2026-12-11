# Dota 2 ability model format

Same format as the League models — read `models/FORMAT.md` first (fields, state, events, effects, expressions,
accuracy rules). Worked Dota example: `models_dota/pudge.json`. This file lists only what is different.

One file per hero: `models_dota/<hero>.json`, `<hero>` being the data key (`pudge`, `magnataur`, `nevermore`…).
The top-level field is `"hero": "<hero>"` (not `champion`).

## Source

```
PYTHONUTF8=1 .venv/Scripts/python src/dota_source.py <hero> [...]          # what the model has to cover
PYTHONUTF8=1 .venv/Scripts/python src/check_dota_models.py <hero> [...]    # validate
```

The dump prints, per ability: its model key, the data ids, behavior flags, damage type, target team/type, whether it
pierces spell immunity, dispellability, the description, cooldown `cd`, mana cost `mc`, and every number (`* key (HEADER) = …`).
Numbers only an upgrade (Aghanim's Scepter / Shard) or a facet uses are not printed and are not modelled.

## Ability keys

Exactly the keys the dump prints: `R` the ultimate (`R2` for a second one), `P` an innate passive (`P2`…), and
`Q W E D F` for the rest in game order. No `P` is required when the hero has no innate. `max_rank` is the number
of levels in the data: 4 for most basics, 3 for most ultimates; omit for passives with no levels.

An ability that is several buttons in the game (three Shadowraze buttons, Morphling's two Attribute Shift buttons…)
is one key; model all buttons inside it and note it in `assumptions`.

## Differences from League

- **Damage types**: Magical → `magic`, Physical → `physical`, Pure → `true` (say "纯粹伤害" in Chinese text).
- **Stats you may use**, in addition to the League names that make sense in Dota (`AD` attack damage, `bAD` bonus attack
  damage, `HP`, `bHP`, `cur_hp`, `missing_hp`, `hp_pct`, `armor`, `mana`, `max_mana`, `AS` attack speed, `MS`,
  `level`, the `t_*` target names): `STR AGI INT` (total attributes), `b_STR b_AGI b_INT` (bonus attributes),
  `primary` (value of the hero's primary attribute; for universal heroes the sum of all three × 0.45, as the game does),
  `spell_amp`, `t_mana`, `t_max_mana`, `t_STR`, `t_INT`. Do not use `AP`.
- **Slows** are positive fractions in `strength` (a `-25` "SLOW" is `"0.25"`); the checker accepts the number with
  either sign or as a percentage.
- **Hero level**: `lerp_level(a, b)` runs over levels 1→18 as in League. Dota goes to 30; use `by_level` or
  `per_level` with explicit levels when the data gives level-based values, and say what you assumed.
- **Spell immunity**: if the dump says `bkbpierce=Yes`, add the sentence "穿透技能免疫" to `assumptions`; if it says
  `No`, say "不穿透技能免疫". Dispellability ("强驱散才能驱散" etc.) goes there too.
- **Cooldown / mana cost**: `cast.cooldown` and `cast.cost` (`{"resource": "mana", "amount": …}`) must equal `cd` / `mc`
  in the dump (a single number when the data has one). Abilities without them: omit, or `cost` resource `none`.
- **Units and allies**: Dota abilities often hit creeps, buildings, allies or illusions differently. Model what heroes get;
  mention the rest in `assumptions`.
- **No description in the data** (the dump says `desc: (none in the data)`): model from the numbers and their headers.
  Everything you infer from the ability's name or from what you know of the game must be listed in `assumptions`,
  each sentence starting with "资料没有说明，".

## Extra vocabulary

- Triggers `attacked` (the hero is hit by an attack) and `ability_cast` (the hero casts any of its own abilities; variable
  `mana_spent` may be declared as an input).
- `"chance": "<expr>"` on an event or an effect: the probability it happens (Juxtapose's illusion chance, bash chance).
- A `buff` with `to` an ally uses the same stat names, meaning the receiver's stat (Empower's `AD` on an ally).
- A single number whose data key says it is a time (`…duration…`, `…delay…`, `…interval…`, `…_time`, `tick`, `fade`)
  only counts where a time belongs: an effect's `duration`, an event's `t` / `every`, a state's `duration`, the amount of
  a `state` effect, `cast.cast_time`, `cast.charges.recharge`.

## State durations that change with rank

Declared states belong to the whole hero, so a rank list in a state's `duration` is checked against every ability's
rank count. Put rank-dependent durations where the state is set, in the effect's `duration`:
`{"type": "state", "op": "set", "name": "x", "duration": "[4, 5, 6, 7]"}`, and leave the state's `duration` as `null`.
(`amount` of a `set` is the state's value, not its duration.)

## Done

A model is done when the checker prints `错误 0` and `缺 0` for it. `提醒` lines are acceptable only if `assumptions`
explains them. A number you cannot place may go in `derived` (`{"<key>": "中文：它是什么、为什么不单独建模"}`) —
use this for display-only numbers (model scale, animation rate, vision of a projectile) and for redundant ones.

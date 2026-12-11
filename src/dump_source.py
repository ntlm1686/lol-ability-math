"""Print the source material for one or more champions (wiki effect text + every number). Usage: python dump_source.py <raw_dir> Zed Darius"""
import json, sys
from pathlib import Path
RAW = Path(sys.argv[1])
M = {v["key"]: v for v in json.load(open(RAW / "meraki_champions.json", encoding="utf-8")).values()}
DD = json.load(open(RAW / "ddragon_en.json", encoding="utf-8"))["data"]
def mods(x):
    return " + ".join(("/".join(f"{v:g}" for v in (m["values"] if len(set(m["values"])) > 1 else m["values"][:1]))) + m["units"][0] for m in x)
for c in sys.argv[2:]:
    m, d = M[c], DD[c]
    print(f"### {c}  attack_range={d['stats']['attackrange']} resource={d['partype']} classes={d['tags']}")
    for slot, forms in m["abilities"].items():
        for fi, a in enumerate(forms):
            cur = None if slot == "P" else d["spells"]["QWER".index(slot)]
            print(f"## {slot}{fi + 1 if fi else ''} {a['name']} | targeting={a['targeting']} affects={a['affects']} dmg={a['damageType']} castTime={a['castTime']} range={a['targetRange']} radius={a['effectRadius']} width={a['width']} speed={a['speed']} angle={a['angle']}")
            print("   cd(wiki)=", mods(a["cooldown"]["modifiers"]) if a.get("cooldown") else None, "| cost(wiki)=", mods(a["cost"]["modifiers"]) if a.get("cost") else None, "| recharge=", a.get("rechargeRate"))
            if cur: print("   cd(patch)=", cur["cooldown"], "cost(patch)=", cur["cost"])
            for e in a["effects"]:
                print("  -", e["description"])
                for l in e["leveling"]:
                    print("      *", l["attribute"], "=", mods(l["modifiers"]))
            if a.get("notes"): print("   notes:", a["notes"][:700].replace("\n", " / "))

import json, sys, collections
m = json.load(open(sys.argv[1], encoding="utf-8"))
d = json.load(open(sys.argv[2], encoding="utf-8"))["data"]
z = json.load(open(sys.argv[3], encoding="utf-8"))["data"]
print("meraki champs", len(m), "ddragon champs", len(d))
mk = {v["key"] for v in m.values()}
print("in ddragon not meraki:", sorted(set(d) - mk))
print("in meraki not ddragon:", sorted(mk - set(d)))
dar = m["Darius"]
print("champ keys:", list(dar.keys()))
print("ability slots:", {k: len(v) for k, v in dar["abilities"].items()})
q = dar["abilities"]["Q"][0]
print(json.dumps(q, ensure_ascii=False, indent=1)[:5000])
cnt = collections.defaultdict(collections.Counter)
n = 0
for c in m.values():
    for slot, abs_ in c["abilities"].items():
        for a in abs_:
            n += 1
            for f in ["targeting", "affects", "damageType", "spellEffects", "resource", "spellshieldable", "projectile", "onHitEffects", "occurrence"]:
                cnt[f][str(a.get(f))[:40]] += 1
            for e in a.get("effects", []):
                for l in e.get("leveling", []):
                    cnt["attribute"][l.get("attribute")] += 1
                    for mod in l.get("modifiers", []):
                        for u in set(mod.get("units", [])):
                            cnt["unit"][u] += 1
print("abilities", n)
for f, c in cnt.items():
    print("==", f, len(c)); print(c.most_common(45))
dq = d["Darius"]["spells"][0]
print({k: dq[k] for k in ["id", "name", "cooldown", "cost", "range", "maxrank", "costType"]})
print(z["Darius"]["name"], z["Darius"]["title"], z["Darius"]["spells"][0]["name"], z["Darius"]["tags"], z["Darius"]["info"])

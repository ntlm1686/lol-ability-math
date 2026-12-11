"""Trim out/*.json into the two data files the report page fetches. Usage: python make_site.py <out_dir> <site_dir>"""
import json, sys
from pathlib import Path
OUT, SITE = Path(sys.argv[1]), Path(sys.argv[2])
D = json.load(open(OUT / "abilities.json", encoding="utf-8"))
keep = ["champion", "champion_zh", "title_zh", "slot", "name_zh", "category", "targeting", "damage_type", "tags",
        "cd", "dmg_formula", "dmg_ref_max", "labelled"]
with open(SITE / "abilities.json", "w", encoding="utf-8") as f:
    f.write("[\n" + ",\n".join(json.dumps({k: r[k] for k in keep}, ensure_ascii=False, separators=(",", ":"))
                               for r in D["abilities"]) + "\n]\n")
S = json.load(open(OUT / "stats.json", encoding="utf-8"))
S.pop("dmg_points"); [v.pop("rank1") for v in S["cd"].values()]
S["patch"], S["ref_stats"] = D["patch"], D["ref_stats"]
json.dump(S, open(SITE / "stats.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
sim = OUT / "similar_site.json"  # written by similarity.py
if sim.exists():
    (SITE / "similar.json").write_bytes(sim.read_bytes())
# ability models: one file with every champion's model, plus checker results
models = {}
for f in sorted((OUT.parent / "models").glob("*.json")):
    m = json.load(open(f, encoding="utf-8"))
    models[m["champion"]] = m
check = json.load(open(OUT / "model_check.json", encoding="utf-8"))
json.dump({"models": models, "check": check}, open(SITE / "models.json", "w", encoding="utf-8"),
          ensure_ascii=False, separators=(",", ":"))
msim = OUT / "model_similarity.json"  # written by model_similarity.py
if msim.exists():
    (SITE / "model_similarity.json").write_bytes(msim.read_bytes())

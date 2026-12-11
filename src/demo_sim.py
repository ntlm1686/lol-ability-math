"""Simulated combos for the two pilot champions. Usage: python demo_sim.py <models_dir>"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from model_lib import load, Sim
M = Path(sys.argv[1])
target = {"max_hp": 2000, "armor": 60, "MR": 45}
zed = load(M / "Zed.json")
stats = {"AD": 200, "bAD": 110, "AP": 0, "level": 11}
ranks = {"P": 1, "Q": 5, "W": 2, "E": 3, "R": 2}
combo = [(0.3, "E"), (0.5, "Q"), (0.9, "AA"), (1.6, "AA")]
print("== 劫 11级 200 AD，目标 2000 血 60 护甲。不开大：E Q A A")
a = Sim(zed, stats, target, ranks); ta = a.run(combo); print("\n".join(a.log)); print(f"   合计 {ta:.0f}\n")
print("== 同样的连招，先开 R（0 秒施放，0.95 秒落地后接 E Q A A）")
b = Sim(zed, stats, target, ranks); tb = b.run([(0, "R")] + [(t + 0.95, x) for t, x in combo]); print("\n".join(b.log))
print(f"   合计 {tb:.0f}，大招多出 {tb - ta:.0f}（{tb / ta:.2f} 倍）\n")
dar = load(M / "Darius.json")
print("== 诺手 11级 180 AD：A W-A Q A A 叠满 5 层后 R")
d = Sim(dar, {"AD": 180, "bAD": 80, "AP": 0, "level": 11, "missing_hp": 600}, {"max_hp": 2600, "armor": 90, "MR": 50},
        {"P": 1, "Q": 5, "W": 1, "E": 2, "R": 2}, {"n_blade_hits": 1})
td = d.run([(0, "AA"), (0.2, "W"), (0.9, "AA"), (1.0, "Q"), (2.4, "AA"), (3.4, "AA"), (3.6, "R")], until=4.5)
print("\n".join(d.log)); print(f"   4.5 秒内合计 {td:.0f}")

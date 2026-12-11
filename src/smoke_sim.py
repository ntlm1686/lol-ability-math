"""Run every model through the simulator once (Q W E AA R AA) to catch models it cannot execute.
Usage: python smoke_sim.py <models_dir>"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from model_lib import load, Sim
STATS = dict(AD=200, bAD=120, AP=100, HP=2500, bHP=800, level=13, armor=80, MR=50, AS=1.0, MS=345, mana=1000,
             max_mana=1000, cur_hp=2500, missing_hp=0, hp_pct=1)
bad = 0
files = sorted(Path(sys.argv[1]).glob("*.json"))
for f in files:
    try:
        s = Sim(load(f), STATS, dict(max_hp=3000, armor=80, MR=50), dict(P=1, Q=5, W=3, E=3, R=2))
        s.run([(0, "Q"), (0.5, "W"), (1, "E"), (1.5, "AA"), (2, "R"), (3, "AA")], until=15)
    except Exception as x:
        bad += 1
        print(f"{f.stem}: {type(x).__name__}: {x}")
print(f"{len(files) - bad} / {len(files)} 个模型能跑完")
sys.exit(1 if bad else 0)

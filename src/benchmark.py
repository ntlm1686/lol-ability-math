"""Does the similarity agree with how players group abilities and champions?
Usage: python benchmark.py <out_dir> [-v]

Each group below is a set that players would call "the same kind of thing". For every member we rank all
other abilities (or champions) by similarity and score how early the other members of its group turn up
(average precision, 1 = they are the nearest neighbours; chance is about group size / total).
The groups were written from general game knowledge before any tuning, not read off the results."""
import sys
from pathlib import Path
import numpy as np

ABILITY_GROUPS = {
    "钩子（把敌人拉过来）": "Blitzcrank/Q Thresh/Q Pyke/Q Nautilus/Q Darius/E Mordekaiser/E",
    "全图直线大招": "Ashe/R Jinx/R Ezreal/R Draven/R Senna/R",
    "远距离传送/支援大招": "TwistedFate/R Shen/R Pantheon/R Galio/R Nocturne/R Ryze/R",
    "不可选中躲技能": "Fizz/E MasterYi/Q Vladimir/W Xayah/R Kayn/R Zed/R",
    "指定目标的硬控": "Pantheon/W Renekton/W Maokai/W Ryze/W Fiddlesticks/Q Rammus/E",
    "造地形": "Anivia/W Trundle/E JarvanIV/R Taliyah/R Azir/R Yorick/W",
    "自身攻速强化": "Tristana/Q Ashe/Q KogMaw/W Olaf/W Xayah/W Jinx/Q",
    "给队友回血": "Soraka/W Sona/W Nami/W Taric/Q Yuumi/E Seraphine/W",
    "给队友套盾": "Janna/E Lulu/E Karma/E Orianna/E Lux/W Ivern/E Milio/E",
    "闪现类位移": "Ezreal/E Kassadin/R Katarina/E Shaco/Q Zoe/R",
    "斩杀大招": "Darius/R Garen/R Chogath/R Pyke/R Urgot/R Veigar/R",
    "团控大招": "Malphite/R Amumu/R Leona/R Sejuani/R Orianna/R Rell/R Neeko/R MonkeyKing/R",
    "死亡相关被动": "Anivia/P Zac/P Sion/P Karthus/P KogMaw/P",
    "隐身": "Twitch/Q Khazix/R Rengar/R Talon/R Pyke/W Akali/W Evelynn/P",
    "指向性突进": "Jax/Q Irelia/Q XinZhao/E Diana/E Yasuo/E Fizz/Q MonkeyKing/E",
    "法术护盾": "Sivir/E Nocturne/W Morgana/E",
    "远程直线消耗": "Nidalee/Q Varus/Q Xerath/Q Zoe/Q Ezreal/Q",
    "直线单体硬控": "Morgana/Q Lux/Q Neeko/E Zyra/E Ahri/E Elise/E",
}
CHAMP_GROUPS = {  # Riot's subclasses, as players use them
    "保护型辅助": "Janna Lulu Nami Sona Soraka Karma Milio Yuumi Seraphine Renata",
    "开团坦克": "Malphite Amumu Leona Nautilus Sejuani Zac Rammus Alistar Maokai Ornn Rell",
    "守护坦克": "Braum Taric TahmKench Shen Galio Poppy",
    "重装战士": "Darius Garen Nasus Mordekaiser Illaoi DrMundo Sett Volibear Trundle Yorick Aatrox Urgot Shyvana",
    "突进战士": "Vi XinZhao JarvanIV Irelia Camille Hecarim Diana LeeSin MonkeyKing Renekton Pantheon RekSai Kled Warwick",
    "决斗剑客": "Yasuo Yone Fiora Jax MasterYi Tryndamere Riven Gwen Viego Belveth",
    "刺客": "Zed Talon Katarina Akali Khazix Rengar Shaco Fizz Leblanc Qiyana Evelynn Ekko Naafiri",
    "爆发法师": "Annie Lux Syndra Veigar Ahri Orianna Brand Zoe Neeko Lissandra Vex",
    "持续法师": "Ryze Cassiopeia Vladimir Swain Karthus Rumble Malzahar AurelionSol Anivia Viktor",
    "远程炮台法师": "Xerath Ziggs Velkoz Hwei",
    "射手": "Ashe Caitlyn Jinx Vayne Ezreal Tristana Draven KogMaw Twitch Sivir MissFortune Lucian Kalista Xayah Kaisa Jhin Aphelios Samira Zeri Smolder",
    "钩子/抓人辅助": "Blitzcrank Thresh Morgana Zyra Bard Rakan Pyke",
    "形态切换": "Jayce Nidalee Elise Gnar",  # added after the user pointed out that Jayce and Nidalee did not come out as similar
}
PAIRS = [("Yasuo", "Yone"), ("Zed", "Talon"), ("Garen", "Darius"), ("Blitzcrank", "Thresh"), ("Xerath", "Ziggs"),
         ("Soraka", "Sona"), ("Janna", "Lulu"), ("Leona", "Nautilus"), ("Malphite", "Amumu"), ("Ashe", "Varus"),
         ("Jax", "Fiora"), ("Lux", "Morgana"), ("Vayne", "Kaisa"), ("Katarina", "Akali"), ("Annie", "Veigar"),
         ("Nasus", "Trundle"), ("Xerath", "Velkoz"), ("Sejuani", "Zac"), ("Kayle", "Kaisa"), ("Tryndamere", "MasterYi"), ("Jayce", "Nidalee"),
         ("Jhin", "Caitlyn")]  # the last two were pointed out by the user after seeing the results


# Thirty more pairs players commonly call alike, written down on 2026-12-11 from game knowledge before their ranks were
# looked at. Nothing has been tuned on them: weights, combo measures and matching rules were all chosen on PAIRS above,
# so these are the honest test. If something is later tuned on them, they stop being one.
PAIRS_FRESH = [("Thresh", "Nautilus"), ("Jinx", "Tristana"), ("Syndra", "Orianna"), ("Fiora", "Camille"), ("Olaf", "Trundle"),
               ("Khazix", "Rengar"), ("Fizz", "Ekko"), ("Brand", "Zyra"), ("Rakan", "Alistar"), ("JarvanIV", "XinZhao"),
               ("Rammus", "Malphite"), ("Corki", "Ezreal"), ("Seraphine", "Sona"), ("Karma", "Lulu"), ("Belveth", "MasterYi"),
               ("Briar", "Warwick"), ("Naafiri", "Talon"), ("Aurora", "Ahri"), ("Milio", "Janna"), ("Heimerdinger", "Zyra"),
               ("Sejuani", "Maokai"), ("Vex", "Annie"), ("KogMaw", "Twitch"), ("Leona", "Alistar"), ("Lucian", "Graves"),
               ("Ahri", "Leblanc"), ("Renekton", "Darius"), ("Riven", "Aatrox"), ("Taric", "Braum"), ("Samira", "Nilah")]


def score(S, keys, groups, own=None):
    """-> {group: (mean average precision, mean recall@10)}"""
    pos = {k: i for i, k in enumerate(keys)}
    out, skipped = {}, []
    for g, members in groups.items():
        m = [k for k in members.split() if k in pos]
        skipped += [k for k in members.split() if k not in pos]
        aps, rec = [], []
        for q in m:
            s = S[pos[q]].copy()
            s[pos[q]] = -9
            if own:  # never match an ability with its own champion's other abilities
                s[[i for i, k in enumerate(keys) if own(k) == own(q)]] = -9
            order = np.argsort(-s)
            rel = {pos[k] for k in m if k != q}
            hits = [r + 1 for r, i in enumerate(order) if i in rel]
            aps.append(np.mean([(j + 1) / h for j, h in enumerate(hits)]))
            rec.append(sum(h <= 10 for h in hits) / min(len(rel), 10))
        out[g] = (float(np.mean(aps)), float(np.mean(rec)), len(m))
    return out, skipped


def report(D, verbose=True):
    res = {}
    a, sk = score(D["ability"], list(D["ability_keys"]), ABILITY_GROUPS, own=lambda k: k.split("/")[0])
    c, sk2 = score(D["champ"], list(D["champs"]), CHAMP_GROUPS)
    k, _ = score(D["champ_kit"], list(D["champs"]), CHAMP_GROUPS)
    champs = list(D["champs"])
    # the same questions asked of three scores: how the kits are built, how the champions are played, and both
    three = {"build": D["champ"]}
    if "champ_play" in D:
        three.update(combo=D["champ_combo"], play=D["champ_play"], all=D["champ_all"])
    by = {}
    for name, S in three.items():
        g_, _ = score(S, champs, CHAMP_GROUPS)
        pr = []
        for x, y in PAIRS:
            if x in champs and y in champs:
                i, j = champs.index(x), champs.index(y)
                s_ = S[i].copy(); s_[i] = -9
                pr.append(int((s_ > s_[j]).sum()) + 1)
        fr = []
        for x, y in PAIRS_FRESH:
            if x in champs and y in champs:
                i, j = champs.index(x), champs.index(y)
                s_ = S[i].copy(); s_[i] = -9
                fr.append(int((s_ > s_[j]).sum()) + 1)
        fresh = {"n": len(fr), "pairs": fr, "top5": round(float(np.mean([r <= 5 for r in fr])), 3), "top10": round(float(np.mean([r <= 10 for r in fr])), 3),
                 "median": float(np.median(fr)), "mean": round(float(np.mean(fr)), 1)}
        by[name] = {"fresh": fresh, "groups": {g: round(v[0], 2) for g, v in g_.items()}, "map": round(float(np.mean([v[0] for v in g_.values()])), 3),
                    "pairs": pr, "top5": round(float(np.mean([r <= 5 for r in pr])), 3),
                    "top10": round(float(np.mean([r <= 10 for r in pr])), 3), "median": float(np.median(pr))}
    if "all" in by:
        # The overall score's weights were chosen on these same pairs. An honest figure: for each pair, pick the weights
        # that do best on the OTHER pairs (same grid), then see where this pair lands.
        grid = [(u / 20, v / 20, 1 - u / 20 - v / 20) for u in range(6, 19) for v in range(0, 9) if 1 - u / 20 - v / 20 > -1e-9]
        P_ = [(champs.index(x), champs.index(y)) for x, y in PAIRS if x in champs and y in champs]
        def rank_of(S, i, j):
            s_ = S[i].copy(); s_[i] = -9
            return int((s_ > s_[j]).sum()) + 1
        R = {w: np.array([rank_of(w[0] * D["champ"] + w[1] * D["champ_combo"] + w[2] * D["champ_play"], i, j) for i, j in P_]) for w in grid}
        obj = lambda r: (r <= 5).mean() + (r <= 10).mean() - np.mean(np.log(r)) / 5
        held = np.array([R[max(grid, key=lambda w: obj(np.delete(R[w], n)))][n] for n in range(len(P_))])
        by["all"]["held"] = {"top5": round(float((held <= 5).mean()), 3), "top10": round(float((held <= 10).mean()), 3),
                             "median": float(np.median(held)), "mean": round(float(held.mean()), 1)}
        for v in by.values():
            v["mean"] = round(float(np.mean(v["pairs"])), 1)
    ranks = []
    for x, y in PAIRS:
        if x in champs and y in champs:
            i, j = champs.index(x), champs.index(y)
            s = D["champ"][i].copy(); s[i] = -9
            ranks.append((x, y, int((s > s[j]).sum()) + 1))
    res = {"ability_map": np.mean([v[0] for v in a.values()]), "ability_r10": np.mean([v[1] for v in a.values()]),
           "champ_map": np.mean([v[0] for v in c.values()]), "champ_kit_map": np.mean([v[0] for v in k.values()]),
           "pairs_top5": np.mean([r <= 5 for *_, r in ranks]), "pairs_median_rank": float(np.median([r for *_, r in ranks]))}
    if verbose:
        print("技能组                     AP    前10召回  人数")
        for g, v in sorted(a.items(), key=lambda t: t[1][0]):
            print(f"  {g:<18}  {v[0]:.2f}   {v[1]:.2f}   {v[2]}")
        print("英雄组（含英雄特征 / 只看技能组）")
        for g in sorted(c, key=lambda g: c[g][0]):
            print(f"  {g:<12}  {c[g][0]:.2f} / {k[g][0]:.2f}   {c[g][2]}")
        print("公认相似的英雄对，在对方的相似榜上排第几：", ", ".join(f"{x}-{y} {r}" for x, y, r in ranks))
        if sk or sk2:
            print("基准里有、数据里没有：", sk + sk2)
    print("汇总", {k_: round(float(v), 3) for k_, v in res.items()})
    if verbose:
        for name, v in by.items():
            print(name, "英雄组", v["map"], "前5", v["top5"], "前10", v["top10"], "中位", v["median"], "均值", v.get("mean"), "留出", v.get("held"), "| 新 30 对", {k_: v["fresh"][k_] for k_ in ("top5", "top10", "median", "mean")}, v["groups"], v["pairs"])
    res["detail"] = {"three": by, "abilities": {g: [round(v[0], 2), v[2]] for g, v in a.items()},
                     "champions": {g: [round(c[g][0], 2), round(k[g][0], 2), c[g][2]] for g in c}, "pairs": ranks}
    return res


if __name__ == "__main__":
    import json
    r = report(np.load(Path(sys.argv[1]) / "model_sim.npz"), verbose=True)
    # the first version of the model similarity (before the features were reworked against this benchmark);
    # measured before the "形态切换" group and the Jayce-Nidalee pair were added
    r["before"] = {"ability_map": 0.216, "ability_r10": 0.277, "champ_map": 0.336, "champ_kit_map": 0.165, "pairs_median_rank": 12.5}
    json.dump({k: (round(float(v), 3) if not isinstance(v, dict) else v) for k, v in r.items()},
              open(Path(sys.argv[1]) / "benchmark.json", "w", encoding="utf-8"), ensure_ascii=False)

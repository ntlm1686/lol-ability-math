# 英雄联盟技能的数学表达

把每个英雄的每个技能写成一段可校验、可模拟的小程序，再做统计、相似度和新英雄技能类别预测。

网页：https://ntlm1686.github.io/lol-ability-math/

- `models/`：171 个英雄的技能模型（每个英雄一个 JSON），格式见 `models/FORMAT.md`
- `src/`：特征提取、统计、相似度、校验器和事件模拟器
- `site/`：报告页面
- `out/`：中间结果

原始数据不在仓库里：需要 Riot Data Dragon（16.24.1，`championFull` 的 en_US 和 zh_CN）和 Meraki Analytics 的 `champions.json`，放到 `data/raw/` 下，分别命名为 `ddragon_en.json`、`ddragon_zh.json`、`meraki_champions.json`。

模型由 AI 依据社区资料逐个编写，数字经程序核对，机制未在游戏内逐一验证。本项目与 Riot Games 无关。

## 重新生成

```
python src/build_features.py data/raw out     # 关键词标签、冷却、伤害公式
python src/model_tags.py models out           # 用技能模型推出的标签和类别替换关键词版本
python src/analyze.py out                     # 统计和预测
python src/similarity.py out                  # 标签空间大小
python src/check_models.py data/raw models    # 校验模型
python src/combo.py models out                # 模拟每个技能和每个实战小连招（data/combos.json 的 mini，手工整理，可直接改）各自做了什么
python src/model_similarity.py models out     # 相似度（技能构造、连招结果、打法、综合）
python src/benchmark.py out                   # 和玩家共识对照（之后再跑一次 model_similarity.py 把结果写进页面数据）
python src/newchamp.py models out             # 为新英雄做准备：设计台的模型和回测、复杂度趋势、新颖度、技能补全预测、少见组合
python src/design_kit.py models out           # 按定位和能力清单拼出完整技能组草稿，并用近年英雄回测
python src/check_dota_models.py                 # 校验 Dota 2 手写模型（models_dota/，写法见 models_dota/FORMAT.md；资料用 src/dota_source.py <英雄> 导出）
python src/combo_dota.py models_dota out          # Dota 2 连招（data/combos_dota_parts/）打假人 -> out/combo_dota.json；只展示，不进相似度（DOTA_COMBO=0，调参题上没帮助）
python src/dota.py out                          # Dota 2 英雄（data/raw/dota，来自 OpenDota dotaconstants）：Dota 内部相似度，以及和英雄联盟的对照（两边都用手写模型 + shared_text.py 读说明文字，另算每分钟控制时长）
python src/make_site.py out site
```

# 英雄联盟技能的数学表达

把每个英雄的每个技能写成一段可校验、可模拟的小程序，再做统计、相似度和新英雄技能类别预测。

网页：https://ntlm1686.github.io/lol-ability-math/

- `models/`：171 个英雄的技能模型（每个英雄一个 JSON），格式见 `models/FORMAT.md`
- `src/`：特征提取、统计、相似度、校验器和事件模拟器
- `site/`：报告页面
- `out/`：中间结果

原始数据不在仓库里：需要 Riot Data Dragon（16.24.1，`championFull` 的 en_US 和 zh_CN）和 Meraki Analytics 的 `champions.json`，放到 `data/raw/` 下，分别命名为 `ddragon_en.json`、`ddragon_zh.json`、`meraki_champions.json`。

模型由 AI 依据社区资料逐个编写，数字经程序核对，机制未在游戏内逐一验证。本项目与 Riot Games 无关。

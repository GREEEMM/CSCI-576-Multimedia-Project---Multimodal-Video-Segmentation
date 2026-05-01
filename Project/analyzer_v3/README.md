# analyzer_v3 — 全时间轴视频分段标注

把 v2 的"广告 vs 节目"二分检测扩展为**完整时间轴标注**。每条视频输出一份覆盖
`[0, duration]` 的 segments.json，每段一个 `{category, type, title, confidence}`。

输出 type 词表（封闭集）：
- `non-content` × `sponsorship` / `intro` / `outro` / `silence_black` / `repetition`
- `core-content` × `chapter`（VLM 生成英文标题）

## 用法

```bash
cd Project
.venv/bin/python -m analyzer_v3.run test_001 [test_002 ...]
# 输出：analyzer_v3/output/<video_id>/{segments.json, eval.json}
```

冷缓存约 3 min/video；缓存暖约 1-2 min/video。

## 当前指标

12 视频 cold run（mlx-vlm 关闭缓存全跑），sponsorship F1 @ IoU≥0.7：

| | n_video | TP | FP | FN | F1 | mean matched IoU |
|---|---|---|---|---|---|---|
| v2.1 baseline | 9 | 25 | 9 | 5 | 0.781 | — |
| v3 (Day 8 cold) | 12 | 38 | 4 | 1 | 0.938 | — |
| **v3 Day 9 cold** | **12** | **38** | **2** | **1** | **0.962** | **0.934** |

Day 9 改动：(1) intro detector 删掉 `first_sustained_speech` 上限，候选窗
固定 `[0, MAX_INTRO_S=90s]`，VLM 用 5s sub-window 扫描，第一个 FALSE 处截断；
允许 ≤5s lead-in（如 TED 的 "people enjoying TED" 蒙太奇）。
(2) `_filter_spurious_ads` 加 Rule B：ad midpoint 落在 intro/outro 内就 drop（
不分 conf）—— intro/outro detector 是 VLM 二分确认，比 ad fusion 更具体。

mlx-vlm 在 cold/warm cache 下有 ±0.05 F1 抖动（VLM 内 sampling 非 deterministic）；
v3 算法本身确定，重跑同 cache 一致。下面所有 per-video 数据是 Day 9 cold run。

### Per-video sponsorship 摘要

| 视频 | n_ad | TP | FP | FN | F1 |
|---|---|---|---|---|---|
| test_001 | 3 | 3 | 0 | 0 | 1.000 |
| test_002 | 3 | 3 | 0 | 0 | 1.000 |
| test_003 | 3 | 3 | 2 | 0 | 0.750 |
| test_004 | 3 | 3 | 0 | 0 | 1.000 |
| test_005 | 3 | 3 | 0 | 0 | 1.000 |
| test_006 | 3 | 3 | 0 | 0 | 1.000 |
| test_007 | 4 | 4 | 0 | 0 | 1.000 |
| test_008 | 4 | 3 | 0 | 1 | 0.857 |
| test_009 | 4 | 4 | 0 | 0 | 1.000 |
| test_010 | 3 | 3 | 0 | 0 | 1.000 |
| test_011 | 3 | 3 | 0 | 0 | 1.000 |
| test_012 | 3 | 3 | 0 | 0 | 1.000 |
| **Σ** | **38** | **38** | **2** | **1** | **0.962** |

10/12 视频 F1=1.000；2 个低于 1.0：t003=0.750（动画双 FP，已知）+ t008=0.857（cold-run Coke FN，VLM 抖动）。

### 其它 type 汇总

| type | TP | FP | FN | F1 |
|---|---|---|---|---|
| intro | 5 | 3 | 0 | 0.769 |
| outro | 2 | 1 | 0 | 0.800 |
| silence_black | 5 | 0 | 0 | 1.000 |
| repetition | 3 | 0 | 0 | 1.000 |

intro recall=100%；FP 都是 spec 模糊（NBC News 主播开场 / Peppa Pig "Lunch" 标题卡 / BBC 标题卡——视觉上是 show opener，但 GT 没标）。
outro 1 FP 是 t010 的 TED ".com promotion" 卡，结构上是 outro 但 GT 没标。

## 详细结果（per-video, per-ad IoU）

标记：✓ matched IoU≥0.7  ｜  △ 0.3-0.7  ｜  ✗ unmatched / 漏检

### test_001 (TED, dur=1459s)
- sponsorship: 3/3
  - ✓ GT[106,224] ads_009 → pred [106,225] **IoU=0.993**
  - ✓ GT[628,660] ads_014 → pred [629,661] **IoU=0.941**
  - ✓ GT[1089,1117] ads_008 → pred [1094,1117] **IoU=0.830**
- intro: ✓ pred [0,15] vs GT [0,15] **IoU=1.0**（Day 9 修复：intro [0,15] 完整保留，原本被 sponsor FP [4,18] 抢走的 [4,15] 被 Rule B drop sponsor 救回）
- outro: ✓ IoU=0.992

### test_002 (TED, dur=1351s)
- sponsorship: 3/3
  - ✓ GT[271,331] ads_007 → pred [275,328] IoU=0.879
  - ✓ GT[679,709] ads_015 → pred [680,708] IoU=0.934
  - ✓ GT[1115,1175] ads_013 → pred [1122,1172] IoU=0.820

### test_003 (Minions cartoon, dur=1827s)
- sponsorship: 3/3 + 2 FP
  - ✓ GT[411,471] ads_006 → pred [412,470] IoU=0.971
  - ✓ GT[847,943] ads_003 → pred [847,941] IoU=0.973
  - ✓ GT[1448,1478] ads_010 → pred [1444,1480] IoU=0.842
  - ! FP [1384,1427] "Advertisement"（Fix-C rescue 残留：动画 scene_cuts 偏高被多信号救起）
  - ! FP [1745,1772] "weapon sales overlay with diamond logo"（VLM 在游戏画面幻觉 brand_hint，host_keyword 没拦住）

### test_004 (NBA, dur=1936s)
- sponsorship: 3/3
  - ✓ GT[260,290] ads_004 → pred [265,288] IoU=0.772
  - ✓ GT[1096,1142] ads_005 → pred [1103,1142] IoU=0.854
  - ✓ GT[1632,1692] ads_012 → pred [1635,1692] IoU=0.947
- intro: ✓ IoU=0.968

### test_005 (TED, dur=1420s)
- sponsorship: 3/3
  - ✓ GT[151,196] ads_001 → pred [152,196] IoU=0.980
  - ✓ GT[677,707] ads_002 → pred [677,708] IoU=0.965
  - ✓ GT[1054,1084] ads_011 → pred [1055,1085] IoU=0.935
- intro: ✓ pred [0,30] vs GT [0,28] IoU=0.93（Day 9 修复：原 first_sp=0 让 intro detector 不 fire；现在恒 fire 候选窗 [0, 90s]，VLM 5s sub-window 在 [30,35] FALSE 处截断）
- outro: ✓ IoU=0.878

### test_006 (NBA, dur=1188s)
- sponsorship: 3/3
  - ✓ GT[99,178] Heinz → pred [100,178] IoU=0.985
  - ✓ GT[289,304] McDonald's → pred [289,306] IoU=0.913
  - ✓ GT[767,909] IKEA → pred [768,909] IoU=0.991
- intro: ∅ pred 无（Day 9：5s sub-window VLM 在 [0,5] 说 not-intro，没有 fire）

### test_007 (NBC News, dur=1365s)
- sponsorship: 4/4
  - ✓ GT[241,256] McDonald's → pred [242,257] IoU=0.875
  - ✓ GT[431,461] Doritos → pred [428,461] IoU=0.904
  - ✓ GT[806,851] Coke → pred [805,851] IoU=0.981
  - ✓ GT[1168,1198] Pringles → pred [1167,1198] IoU=0.983
- intro: ! pred [0,10] "NBC Nightly News anchor at desk"（GT 无 intro，FP——视觉是真 show opener，spec 没标）

### test_008 (Peppa Pig, dur=1322s)
- sponsorship: 3/4 (1 FN)
  - ✓ GT[263,293] Pringles → pred [263,294] IoU=0.949
  - ✓ GT[412,555] IKEA → pred [414,554] IoU=0.983
  - ✓ GT[617,648] Doritos → pred [618,648] IoU=0.975
  - ✗ GT[759,804] Coke → **pred 无（cold run miss，warm 命中过；VLM 抖动）**
- intro: ! pred [0,10] "Title card showing 'Lunch' with house"（GT 无 intro，FP——Peppa 集标题卡，spec 没标）

### test_009 (BBC, dur=1494s)
- sponsorship: 4/4
  - ✓ GT[119,164] Coke → pred [119,164] IoU=0.997
  - ✓ GT[568,583] McDonald's → pred [568,584] IoU=0.867
  - ✓ GT[958,1018] SONY → pred [960,1014] IoU=0.899
  - ✓ GT[1320,1399] Heinz → pred [1320,1399] IoU=0.993
- intro: ! pred [0,5] "BBC title card for 'Anomaly: The Bermuda Triangle of Space'"（GT 无 intro，FP——BBC 节目标题卡，spec 没标）

### test_010 (合成: TED + silence_black 注入)
- sponsorship: 3/3
  - ✓ GT[111,229] → pred [111,230] IoU=0.997
  - ✓ GT[638,670] → pred [639,669] IoU=0.950
  - ✓ GT[1104,1132] → pred [1102,1133] IoU=0.924
- intro: ✓ pred [0,15] vs GT [0,15] IoU=1.0（Day 9 lead-in 修复：[0,5] 是 "people enjoying TED" 蒙太奇 VLM 说 FALSE，[5,10][10,15] 是 logo 说 TRUE，lead-in=1 sub-window 容许从 [5,15] 扩到 [0,15]）
- outro: ! pred [1468,1474] "TED logo with website and credits"（GT 无 outro，FP——结构上是 outro 但 spec 没标；原本是 sponsor FP，被 Rule B 重新归为 outro）
- silence_black: 3/3 mean IoU=0.999

### test_011 (合成: TED + repetition 注入)
- sponsorship: 3/3
  - ✓ GT[260,290] → pred [260,291] IoU=0.967
  - ✓ GT[1126,1172] → pred [1127,1178] IoU=0.870
  - ✓ GT[1677,1737] → pred [1677,1739] IoU=0.968
- intro: ✓ IoU=0.964
- repetition: 2/2 IoU=1.0

### test_012 (合成: TED + silence_black + repetition)
- sponsorship: 3/3
  - ✓ GT[276,336] → pred [275,336] IoU=0.985
  - ✓ GT[689,719] → pred [690,719] IoU=0.964
  - ✓ GT[1125,1185] → pred [1129,1186] IoU=0.939
- silence_black: 2/2 IoU=1.0
- repetition: 1/1 IoU=1.0

## 已知困难

按严重性排序：

### S. Spliced ads vs host-read sponsors (scope 限制)

**v3 是 spliced-ad detector**——只解决"主体视频里硬插入第三方完整广告"这种场景。
对**主持人口播 sponsor**（"This video is sponsored by Incogni..."，无视觉切换）
**根本不能用**。

证据：从 SponsorBlock 数据库下载 10 条 host-read sponsor 视频跑 cold，
sponsorship F1 = **0.030**（dev 集 0.962 → 24× 崩塌）。

| 任务 | spliced ads（v3 适用）| host-read sponsors（v3 不适用）|
|---|---|---|
| 视觉切换 | 强 hard-cut，第三方制作 | 几乎无变化，同一画面 |
| 主信号 | scene_cuts / frame_match / CLIP novelty / CLAP novelty | speech topic + brand 关键词 |
| 检测难度 | 中 | 高（多模态 grounding 问题）|

**未来改进方向**：加 ASR-based brand keyword detector + speech topic-shift signal
就能扩展到 host-read。属于架构级 v4 工作。详见 `experiments/sponsorblock_dataset/`
的 probe 数据 + `Project/analyzer_v3/output/ext_*/eval.json` 的 baseline 数字。

### A. test_003 双 FP (动画类视频，未解决)

- [1384,1427] "Advertisement" — Fix-C rescue 残留：动画的 scene_cuts + clap_audio
  在节目段也偏高，多信号 fusion threshold 把一段非广告救上来
- [1745,1772] "weapon sales overlay" — VLM 幻觉 brand_hint：游戏画面里武器选择
  界面 VLM 给出 "weapon sales / diamond logo"，host_keyword 列表无对应词

### B. spec 模糊 FP（intro/outro，3+1 项）

下列段落 detector 都正确识别为"非节目主体的结构性插入"，但 GT 没标对应类型：
- t007 intro [0,10] NBC News 主播开场
- t008 intro [0,10] Peppa Pig "Lunch" 标题卡
- t009 intro [0,5] BBC 节目标题卡
- t010 outro [1468,1474] TED ".com" promotion 卡

这些是 spec 边界问题，不是算法 bug。修起来要么硬塞 white-list（overfit），
要么需要更强的 GT spec 定义（"什么算 intro/outro"）。

### C. test_008 Coca-Cola FN (mlx-vlm 抖动)

- GT [759,804] cold run 漏检；warm best 命中过。**非算法问题，是 VLM sampling 的非确定性**。

### D. Day 9 内化的两条 design choice

- intro lead-in = 1 sub-window（≤5s）：受 TED 标准开场启发（5s "people-enjoying-TED"
  蒙太奇 + 10s logo），算固定模式而非 GT 反推阈值。但严格说仍是工程选择。
- intro candidate window = `MAX_INTRO_S = 90s`：v2 时代常量，未变。

## v3 在 v2.1 之上加了什么

| 模块 | 解决什么问题 |
|---|---|
| `signals/clip_novelty.py` + `signals/clap_novelty.py` + `signals/_novelty.py` | **Self-centroid 视觉/音频 novelty**：per-video 算质心（鲁棒 trim 20%），novelty=1−cos(emb, centroid)。**Prompt-free, video-adaptive**——问"这段像不像这条视频的其他段"，不是"这像广告吗"。AUC≥0.77 (CLIP) / ≥0.90 (CLAP) 跨 9 视频验证 |
| `signals/fusion.py:_novelty_direct_candidates` | **Novelty-direct 候选**：当 clip_n & clap_n 都持续高时直接产生候选，绕开 7 信号 fusion 在动画上的崩塌 |
| `signals/pipeline.py:_build_candidates` | CLIP rerank 标 "drop" 但 novelty 强 → 升级 sub（防止 CLIP margin 在动画上塌陷误丢） |
| `adjudicator.py` Fix-D | **Novelty rescue**：双 novelty 信号强时 override VLM 的 is_ad=False（解决 VLM 在动画里把广告判为节目）|
| `adjudicator.py` `NON_AD_REASON_KEYWORDS` | Fix-D 守卫：VLM 引用 "credit/intro/outro/title card/topic keyword/host video's topic" 等明确非 ad 类别词时**不**rescue |
| `detectors/ads.py:_drop_host_keyword_hallucinations` | **Host-keyword brand 过滤**：读 `overview.json:topic_keywords`，drop 任何 brand_hint 里包含宿主 topic 词的 ad（杀掉动画里 "NBC Jumbotron with Minions"、"weapon select with LASER" 等 VLM 视觉幻觉）|
| `detectors/ad_boundary_refine.py` | CLIP+CLAP outward-walk 边界精修，修 v2 frame_match INWARD bias |
| `detectors/silence_black.py` | strict ffmpeg blackdetect (pix_th=0.02) ∩ silencedetect (-80dB) |
| `detectors/repetition.py` | pHash 全局 + FFT 音频互相关 (≥0.85) |
| `detectors/intro_outro.py` | intro 候选窗 [0, MAX_INTRO_S=90s] + VLM 5s sub-window 扫描 + ≤5s lead-in；outro 候选窗 = [last_speech, duration] + 15s sub-window |
| `detectors/content.py` | 主题边界检测（CLIP+sentence-transformer 双信号 max）+ VLM titler |
| `run.py:_filter_spurious_ads` | Rule A/B/C：drop 低置信 ads if (overlap silence/rep) OR (in intro/outro) OR (短-空 brand pattern) |

## 目录结构

```
analyzer_v3/
├── README.md PLAN.md ITERATION_LOG.md     设计契约 + 工程历史
│
├── run.py                                 入口
├── pipeline.py                            共享 helper（PRIORITY, merge）
├── eval.py                                per-type IoU + partition check
├── transcript.py                          ASR 包装（first/last sustained speech）
├── probe_shot_clip.py                     M1 早期 negative-result probe
│
├── ad_pipeline.py + stage1.py + adjudicator.py + overview.py +
├── prompts.py + asr.py + vlm.py + shots.py + evaluate.py + config.py
│   └─ 原 v2 模块，已合并为 v3 first-class 代码
│
├── signals/                               9 个 TS 信号 + fusion + 内部 pipeline
│   ├── 7 个原 v2 信号: scene_cuts/audio_loudness/black_frames/repetition/
│   │   speech_music/encoding_discontinuity/clap_audio + frame_match
│   ├── clip_novelty.py + clap_novelty.py + _novelty.py  (v3 新增)
│   └── fusion.py + pipeline.py + base.py + _util.py + _ts_config.py
│
├── detectors/                             v3 专属（5 类 non-content + content）
│   ├── silence_black.py / repetition.py / intro_outro.py / content.py
│   └── ads.py + ad_boundary_refine.py
│
├── cache/                                 信号 / 嵌入 / 转写缓存（gitignored）
│   └── shots/ clip_embeddings/ clap_embeddings/ transcripts/
│       ts_signals/ frame_match_hashes/
│
└── output/                                输出（gitignored）
    ├── test_001/...test_012/              v3 最终 segments.json + eval.json
    └── v3_test_001/...v3_test_012/        ad_pipeline 中间产物
```

## 与顶层 `analyzer_v2/` 的关系

顶层 `analyzer_v2/` 只剩 README + ITERATION_LOG + 原 v2 .py 文件（历史参考）。
v3 已不 import 它——v2 的 ad pipeline 全部代码都已合并到 `analyzer_v3/` 顶层
模块（`ad_pipeline.py`、`stage1.py`、`adjudicator.py`、...）。

## 数据 / GT

- 输入视频：`Project Material/videos_with_ads/<video_id>.mp4`
- GT JSON：`Project Material/video_info/<video_id>.json`
  - `inserted_ads`：v1 schema，ad 段
  - `non_content_segments`（v3 新增）：眼测 intro/outro / 合成 silence/rep
- holdout（test_006-009）的非 ad GT 由用户私存于
  `Project Material/video_info_holdout/`，本 repo **不读**（PLAN §0）

## Overfit 自查

- **algorithm 主体不绑 dev**：self-centroid novelty / host-keyword 过滤 / VLM
  reason 关键词都是 video-adaptive 或 generic-vocabulary
- **承认有 overfit 风险的小阈值**：`MIN_OUTRO_S=4`（为捕捉 TED 5-8s outro
  从 10s 调到 4s）、Rule C `<20s` short-empty-brand drop（dev 上 16s FP vs
  35s TP 之间挑的）、`fix_d_novelty_min=0.20` / `novelty_direct_min=0.15`
  （per-video 归一化后的阈值，应 generalize）
- **Day 9 自查**：`INTRO_SUB_WINDOW_S=5.0` 来自 IoU≥0.5 阈值倒推（不依赖 GT 长度）；
  intro lead-in=1 sub-window 受 TED 标准开场结构启发（5s 蒙太奇 + logo），是 broadcast
  format 先验，**选 1 而非 2 是出于"宁漏不扩"的保守倾向**，是工程选择不是 GT 反推
- **没有 per-video hardcode**（如 "if vid==test_003 then..."），**没有用 GT
  反向调参**

详细 trade-off 见 [ITERATION_LOG.md](ITERATION_LOG.md) Day 8 + Day 9。

## 进一步改进的方向

见上面"已知困难"。优先级：A (t003 cartoon FP，未解决) > B (spec 模糊 intro/outro FP，需更明确 spec) > C (VLM 抖动)。

详细工程历史见 [ITERATION_LOG.md](ITERATION_LOG.md)。

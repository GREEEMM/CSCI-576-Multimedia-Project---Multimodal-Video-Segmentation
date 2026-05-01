# analyzer_v3 — Plan

**目标**：把 v2 的"ad vs core-content 二分检测"扩展为**全时间轴分段标注**。每条视频输出一个覆盖 `[0, duration]` 的 segments.json，每段带 `category / type / title / confidence`。

**状态**：M1–M6 + Day 7 cleanup + Day 8 novelty 全部完成（见 `ITERATION_LOG.md`）。
**v3 现已 self-contained**：v2 整包已合并为 v3 first-class 模块（无单独 `_v2/`
子目录；详见 `README.md` 目录结构），v3 不再 import 顶层 `analyzer_v2/`，所有
v2 模块都可自由修改。

**当前指标**（9 视频 sponsorship F1 @ IoU≥0.7）：

| | TP | FP | FN | F1 |
|---|---|---|---|---|
| v2.1 baseline | 25 | 9 | 5 | 0.781 |
| **v3 latest** | **30** | **1** | **0** | **0.984** |

Recall = 100%，超过 0.781 目标 +0.203 绝对（+26% 相对）。

---

## §0 Dev / Holdout 隔离规则（不可越界）

为了防止过拟合，5 类 non-content 中除 `sponsorship` (= ad) 外，**holdout 集的 GT 对开发者（包括 Claude）不可见**。

| 集合 | 视频 | 可见的 GT |
|---|---|---|
| **dev** | test_001-005 | ad GT（沿用） + intro/outro **眼测**标注（用户给） |
| **dev (synthetic)** | test_010, test_011, test_012 | 全部 frame-accurate GT（合成器自动写） |
| **holdout** | test_006-009 | **仅 ad GT**。intro/outro/silence_black/repetition GT 由用户私存于 `Project Material/video_info_holdout/`，Claude 承诺不读 |

**Claude 的纪律**（写在这里以约束未来 session）：
- 不打开 `Project Material/video_info_holdout/`
- 不通过观看 test_006-009 视频画面/听音频反推 intro/outro/silence/rep 时间
- 不在迭代中问用户"test_006 的 intro 在哪"
- 不基于 test_006-009 的 non-ad 输出反向调参 —— 那是 holdout 过拟合
- 设计与调参**只在** test_001-005 + test_010-012 上做
- 最后一次性冷跑 test_006-009，结果上交用户打分

违反任何一条 → 那次结果作废，重新设计。

---

## §1 目标 & 成功判据

| Type | 训练集 | 评估集 | 判据 |
|---|---|---|---|
| `sponsorship` (ad) | test_001-009 现 30 GT | 同上 | **F1 @ IoU≥0.7 ≥ 0.781**（不退步），边界越精准越好；最高目标 ≥ 0.85 |
| `intro` | test_001-005 dev | test_006-009 holdout | dev 上人工 spot-check；holdout 一次冷跑用户打分（IoU≥0.5 即 TP，因为眼测 GT 本身 ±2s） |
| `outro` | 同上 | 同上 | 同上 |
| `silence_black` | test_010-012 dev | test_006-009 holdout | dev 合成 GT 上 **IoU≥0.95**（frame-accurate 可达）；holdout 用户打分 |
| `repetition` | test_010-012 dev | test_006-009 holdout | dev 合成 GT 上 **IoU≥0.9** + ref 配对正确；holdout 用户打分 |
| `chapter` | n/a | 全部 | **无自动指标**。VLM 生成的 title 用户人评（合理性、覆盖度） |

整体一致性约束：
- 输出 segments 时间上**无重叠、无空隙**，union = `[0, duration]`
- 每个 segment 必有 type；不允许"未知"

---

## §2 Schema（已锁）

输出文件：`analyzer_v3/output/<run_name>/segments.json`

```json
{
  "video_id": "test_001",
  "duration": 1459.0,
  "generated_at": "2026-04-29T14:30:00Z",
  "analyzer_version": "v3.0",
  "segments": [
    {"start": 0.0,    "end": 15.3,   "category": "non-content", "type": "intro",       "title": "TED intro",                          "confidence": 0.92},
    {"start": 15.3,   "end": 106.4,  "category": "core-content","type": "chapter",     "title": "Speaker introduces happiness study", "confidence": 0.7},
    {"start": 106.4,  "end": 224.4,  "category": "non-content", "type": "sponsorship", "title": "iPhone ad",                          "confidence": 0.98},
    {"start": 224.4,  "end": 1454.0, "category": "core-content","type": "chapter",     "title": "Synthetic happiness experiment",     "confidence": 0.7},
    {"start": 1454.0, "end": 1459.0, "category": "non-content", "type": "outro",       "title": "TED outro card",                     "confidence": 0.9}
  ]
}
```

**Type 词表（封闭集）**：

| category | type | 说明 |
|---|---|---|
| `non-content` | `sponsorship` | 插入广告（沿用 v1 命名） |
| `non-content` | `intro` | 节目片头：logo / 标题卡 / 主题音乐（合并 v1 的 transition + bumper） |
| `non-content` | `outro` | 节目片尾：致谢 / credits |
| `non-content` | `silence_black` | 黑屏 + 静音段（≥ 3s） |
| `non-content` | `repetition` | 视频内视觉重复段（首次算 content，后续副本算 non-content） |
| `core-content` | `chapter` | 节目主体内容，按主题/场景切分 |

**confidence 各 type 的来源**：

| type | confidence 计算 |
|---|---|
| `sponsorship` | v2 现成的 VLM adjudicator 置信度 |
| `intro` / `outro` | position prior × 视觉/音频证据强度 |
| `silence_black` | 黑帧比例 × (1 − loudness)，几乎二值（≥0.99 或缺席） |
| `repetition` | perceptual hash 相似度（最高匹配对的 score） |
| `chapter` | 固定 0.7（与 v1 一致） |

---

## §3 数据 & GT 协议

### 3.1 video_info JSON 字段扩展

在现有 `Project Material/video_info/test_00X.json` 加一个 **新字段** `non_content_segments`，与 `inserted_ads` 并列，**不动现有 ad 字段**：

```json
{
  "inserted_ads": [
    {"final_video_ad_start_seconds": 106.2, "final_video_ad_end_seconds": 224.4, "ad_brand": "Apple"}
  ],
  "non_content_segments": [
    {"type": "intro", "start": 0.0,    "end": 15.3,   "source": "eyeball"},
    {"type": "outro", "start": 1454.0, "end": 1459.0, "source": "eyeball"}
  ]
}
```

`source` 字段的取值与精度承诺：

| source | 含义 | IoU 评估容忍度 |
|---|---|---|
| `eyeball` | 用户眼测，秒级 | IoU≥0.5 即 TP |
| `synthetic` | 合成器写入，frame-accurate | IoU≥0.9 |

### 3.2 Holdout GT 的物理隔离

用户在 `Project Material/video_info_holdout/test_00X.json` 写 test_006-009 的非 ad GT。文件结构同上（仅 `non_content_segments` 字段）。

**Claude 在所有 session 中承诺不读取该目录**。该目录应加入 `.claude_ignore` 或类似机制（v3 启动时自动 grep `video_info_holdout` 在最近的工具调用记录里出现没有，作为自检）。

### 3.3 test_010-012 合成器规格

**位置**：`Project/dataset_builder_v3/`（新建，`dataset_builder/` 弃用）

**源材料**：从 `Project Material/videos_with_ads/test_00X.mp4` 中挑（已含教师插入的 ads）。注意 test_010+ 因此**同时含原 ads + 新注入 non-content**，能测两件事：
1. 新 detector 是否检出新模式
2. 新 detector 是否误伤现有 ads

**三条合成视频**：

| 视频 | 基础 | 注入 |
|---|---|---|
| **test_010** | test_001 | 在 200s / 600s / 1000s 各注入 5s 的纯黑 + 静音段 |
| **test_011** | test_004 | 复制 [300, 330] 段，粘贴到 800s（重编码以模糊 byte hash）；复制 [100, 115] 段粘贴到 1200s |
| **test_012** | test_002 | 同时注入 silence_black（× 2）+ repetition（× 1） |

**合成器子模块**（`dataset_builder_v3/`）：
- `inject_silence_black.py` — ffmpeg 在指定时间插入黑帧 + 静音
- `inject_repetition.py` — ffmpeg 复制片段，粘贴到指定时间，整体重编码（CRF 23）
- `synth_test.py` — 编排上述子模块，按配置生成视频 + 自动写 `non_content_segments`

**输出结构**：
```
Project/dataset_builder_v3/
├── inject_silence_black.py
├── inject_repetition.py
├── synth_test.py
└── recipes/
    ├── test_010.yaml
    ├── test_011.yaml
    └── test_012.yaml

Project Material/videos_with_ads/test_010.mp4   ← 合成产物
Project Material/video_info/test_010.json       ← 合成 GT，inserted_ads 沿用基础视频 + 时间偏移
```

---

## §4 架构（高层）

```
                            ┌────────────────────────────────┐
                            │  Stage 0: Preprocess (cached)  │
                            │  - shot bounds (PySceneDetect) │  ← 复用 v2
                            │  - black_frames timeline       │  ← 复用 v2
                            │  - audio loudness timeline     │  ← 复用 v2
                            │  - CLIP per-frame embeddings   │  ← 复用 v2
                            │  - perceptual hash per shot    │  ← 新
                            │  - Whisper transcript (word ts)│  ← 新
                            └─────────────┬──────────────────┘
                                          │
              ┌─────────┬─────────────────┼─────────────────┬─────────┐
              ▼         ▼                 ▼                 ▼         ▼
        ┌─────────┐┌─────────┐    ┌──────────────┐  ┌──────────┐┌──────────┐
        │ Br A:   ││ Br B:   │    │ Br C:        │  │ Br D:    ││          │
        │ ad      ││ intro   │    │ silence_black│  │ rep      ││          │
        │ (= v2.1 ││ outro   │    │ rule-based   │  │ pHash    ││          │
        │  + bdry ││ head/   │    │              │  │ global   ││          │
        │ refine) ││ tail    │    │              │  │          ││          │
        └────┬────┘└────┬────┘    └──────┬───────┘  └─────┬────┘└──────────┘
             │          │                │                │
             └──────────┴────────────────┴────────────────┘
                                 ▼
                  ┌──────────────────────────────┐
                  │ Stage 2: Merge non-content   │
                  │ Resolve overlaps by priority:│
                  │ ad > intro/outro > silence > │
                  │ repetition                   │
                  │ Snap boundaries to shot      │
                  └─────────────┬────────────────┘
                                ▼
                  ┌──────────────────────────────┐
                  │ Stage 3: Content segmenter   │
                  │ on remaining time            │
                  │ candidates = shots in content│
                  │ score = transcript-emb-jump  │
                  │       ∩ CLIP-shot-jump       │
                  └─────────────┬────────────────┘
                                ▼
                  ┌──────────────────────────────┐
                  │ Stage 4: VLM titler          │
                  │ for each chapter:            │
                  │   keyframes + transcript     │
                  │   → Qwen3-VL → title         │
                  └─────────────┬────────────────┘
                                ▼
                  ┌──────────────────────────────┐
                  │ Stage 5: Output              │
                  │ assemble segments.json       │
                  │ assert partition of [0, T]   │
                  └──────────────────────────────┘
```

**Overlap 优先级**（处理时间冲突）：

```
sponsorship  >  intro/outro  >  silence_black  >  repetition  >  chapter
（最高，不可被覆盖）                                        （最低）
```

理由：
- ad 是最硬的 GT，覆盖一切
- intro/outro 在固定位置，与中段内容很少冲突
- silence_black 可能落在 intro 内部（intro 常有黑屏淡入） → intro 吃掉
- repetition 可能与任何视觉相似段冲突 → 最低
- chapter 是兜底，吃掉所有未被认领的时间

---

## §5 模块拆分 & 实现顺序

按依赖 + 由易到难，分两轨（合成 + 检测）并行推：

### Track 1: 数据 + 评估基础设施（先做）

| Step | 模块 | 输入 | 输出 | 验收 |
|---|---|---|---|---|
| 1.1 | `dataset_builder_v3/inject_silence_black.py` | mp4 + 注入时间表 | 新 mp4 | ffprobe 验证黑帧 + 静音存在 |
| 1.2 | `dataset_builder_v3/inject_repetition.py` | mp4 + (src, dst) 时间表 | 新 mp4 | 视觉重复肉眼可见 |
| 1.3 | `dataset_builder_v3/synth_test.py` | recipe yaml | mp4 + video_info json | test_010-012 生成完成 |
| 1.4 | `analyzer_v3/eval.py` | segments.json + video_info | per-type IoU 报告 | 在 test_010-012 上自报"100% TP"（GT = 预测时） |

### Track 2: 检测器（按由易到难）

| Step | 模块 | 依赖 | 验收 |
|---|---|---|---|
| 2.1 | Stage 0 preprocess（接 Whisper + pHash） | v2 cache 接口 | 9 视频跑通，cache 可复用 |
| 2.2 | Branch C: silence_black detector | preprocess | test_010 上 IoU≥0.95 |
| 2.3 | Branch D: repetition detector（pHash 全局） | preprocess | test_011 上 IoU≥0.9 + ref 配对正确 |
| 2.4 | Branch B: intro/outro detector（头/尾 60s 启发式） | preprocess | test_001-005 dev 上人工 OK |
| 2.5 | Branch A: ad pipeline（lift v2.1 + boundary refine 实验） | 全部 v2 模块 | F1@IoU≥0.7 ≥ 0.781 在 test_001-005 |
| 2.6 | Stage 2: merge logic | 2.1-2.5 | partition 验证通过 |
| 2.7 | Stage 3: content segmenter | 2.6 + transcript | test_001-005 dev 上人工 OK |
| 2.8 | Stage 4: VLM titler | 2.7 | title 英文、≤ 10 词、上下文相关 |
| 2.9 | Stage 5: output assembly | all | segments.json 通过 schema validator |

### 关键技术决策（待 implementation 时再展开）

- **pHash 算法**：`imagehash.phash` 64-bit，距离阈值 ≤ 6 视为重复（先经验值，到时调）
- **Whisper 模型**：复用 `mlx-whisper` `tiny.en` / `small`（看实际转写质量），用 word timestamps
- **Content boundary scorer**：sentence-BERT 多语言模型 + CLIP shot-mean embedding，余弦距离 z-score
- **VLM titler prompt**：英文，给 3-5 keyframes + 该 chapter 的 transcript chunk，要求 ≤ 10 词标题

---

## §6 评估 protocol

`analyzer_v3/eval.py` 输出 `eval.json`，分类汇总：

```json
{
  "video_id": "test_001",
  "by_type": {
    "sponsorship": {"P": 1.0, "R": 1.0, "F1": 1.0, "iou_thresh": 0.7, "TP": 1, "FP": 0, "FN": 0,
                    "matched_iou": [0.99]},
    "intro":       {"P": 1.0, "R": 1.0, "F1": 1.0, "iou_thresh": 0.5, "TP": 1, "FP": 0, "FN": 0,
                    "matched_iou": [0.85]},
    "outro":       {"P": 1.0, "R": 1.0, "F1": 1.0, "iou_thresh": 0.5, "TP": 1, "FP": 0, "FN": 0,
                    "matched_iou": [0.92]}
  },
  "partition_check": {"covered_seconds": 1459.0, "total_seconds": 1459.0, "gap_count": 0, "overlap_count": 0},
  "chapter_count": 2
}
```

匹配算法：每个 type 内独立做贪心 IoU 匹配（沿用 v2 评估器），不允许跨 type 匹配。

---

## §7 里程碑

| M | 内容 | 退出条件 |
|---|---|---|
| **M1** | Track 1 完成（合成器 + eval framework） | test_010-012 mp4 + json 在 `Project Material/videos_with_ads/` 与 `video_info/`；`analyzer_v3/eval.py` 在 GT=pred 时自报全 TP |
| **M2** | Branch C + D | silence_black IoU≥0.95 on test_010；repetition IoU≥0.9 + ref 配对 on test_011 |
| **M3** | Branch B (intro/outro) | test_001-005 上人工 spot-check OK |
| **M4** | Branch A (ad pipeline 端口 + boundary refine) | test_001-005 上 F1@IoU≥0.7 ≥ 0.781（不退步） |
| **M5** | Stage 2-5 全链路 | test_001-005 + test_010-012 上 segments.json 通过 partition 校验，VLM title 人工 OK |
| **M6** | **Holdout 冷跑** | 一次跑完 test_006-009，输出交用户打分。**全过程不看 holdout GT** |

每 M 完成后追加一条 ITERATION_LOG（见 §8）。

---

## §8 记录约定

- 本目录新建 `analyzer_v3/ITERATION_LOG.md`（仿 v2 格式）。每个 M 完成 / 重要决策 / 失败 probe 都写一条
- 模块级文档写在各子模块的 README（如 `dataset_builder_v3/README.md`、`analyzer_v3/detectors/README.md`）
- 不在 PLAN.md 里更新进度；PLAN.md 是设计契约，进度走 ITERATION_LOG

---

## §9 已知风险 & 未决问题

| 风险 | 应对 |
|---|---|
| pHash 在重编码后距离变大，阈值难定 | M2 时在 test_011 上扫阈值 |
| Whisper 在 test_003（动画）转写质量差 | 接受可能塌陷，content 分段 fallback 到 CLIP-only |
| VLM titler 输出不稳（过长/中英混杂/胡编） | prompt 强约束 + 后处理截断 + 重试 |
| intro/outro 启发式过拟合 dev 5 条 | M6 holdout 冷跑必须一次成型，不允许看到 holdout 后回去调参 |
| 新增 4 类 non-content 后 ad detector 性能退化 | M4 必须在 test_001-005 上保住 0.781 才能继续 |

---

## §10 范围 / 边界（已实施版）

**v3 与 v2 的关系（最终落地）**：
- v2 的所有模块（`main`/`stage1`/`adjudicator`/`overview`/`prompts`/`asr`/
  `vlm`/`shots`/`evaluate`/`config` + `signals/*`）已**合并为 v3 first-class
  模块**，扁平存放在 `analyzer_v3/` 顶层。`main.py` 改名为 `ad_pipeline.py`
  以表明用途
- 顶层 `analyzer_v2/` 只剩历史参考（README + ITERATION_LOG），不再被 import
- v3 在 ad_pipeline 输出之上额外加：
  - `signals/clip_novelty.py` + `clap_novelty.py` + `_novelty.py` — **self-centroid 视觉/音频 novelty 信号**（Day 8 新增）
  - `signals/fusion.py:_novelty_direct_candidates` — novelty-direct 候选生成（Day 8）
  - `signals/pipeline.py:_build_candidates` 升级 — CLIP rerank "drop" override（Day 8）
  - `adjudicator.py` Fix-D — novelty rescue + reason keyword guard（Day 8）
  - `detectors/ads.py:_drop_host_keyword_hallucinations` — host-keyword brand 过滤（Day 8）
  - `detectors/ad_boundary_refine.py` — CLIP+CLAP outward-walk，修 frame_match 的 INWARD bias
  - `run.py:_filter_spurious_ads` — Rule A/B/C，过滤 Fix-A 把 silence_black/intro/short-noise 误升 ad 的情况
- 合并后**所有合并进来的 v2 模块都可以自由修改**（不再守 "v3 不动 v2" 原则）

**已知不可解决 → 已被 Day 8 novelty 突破**：

- ~~**test_003 (Despicable Me 动画)**：v2.1 inherent 失败~~  ← Day 8 用 self-centroid
  novelty 信号 + Fix-D rescue + host-keyword brand 过滤把 t003 从 F1=0 推到
  F1=0.857（3/3 TP recall + 1 FP）
- ~~**test_005 ad1/ad2 over-stretch**~~ ← Day 8 用 novelty 信号让 Stage 1 出更紧
  的候选，t005 从 F1=0.333 推到 F1=1.000（3/3 TP）

**仍未解决**：
- test_003 [1390-1427] 唯一剩余 FP：Fix-C 救援的（动画里 scene_cuts +
  clap_audio 自然偏高）。修需要动 Fix-C，但 Fix-C 在其他视频里救了真广告
  （如 t009 [200,207]），动它有风险

**仍不在 v3 scope**：
- 跨视频模板库（intro/outro 复用） —— 单视频独立判断
- Real-time / streaming 处理 —— 离线批处理
- 多语言 title（仅英文）
- UI / 可视化工具（命令行输出 + JSON 即可）

---

**最终状态**：所有 milestone 完成。代码入口 `python -m analyzer_v3.run <video_id>`；v3 完整目录结构见 `analyzer_v3/README.md`。

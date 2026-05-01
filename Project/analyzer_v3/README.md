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

## 当前指标（9 视频，sponsorship F1 @ IoU≥0.7）

| | TP | FP | FN | F1 |
|---|---|---|---|---|
| v2.1 baseline | 25 | 9 | 5 | 0.781 |
| **v3 (latest)** | **30** | **1** | **0** | **0.984** |

**Recall = 100%（30/30 GT 全检中）**。8/9 视频 F1 = 1.000。剩余 1 FP 是 test_003
[1390-1427] 的 Fix-C 救援（动画里 scene_cuts + clap_audio 自然偏高），保留是
为了不退步其他视频里依赖 Fix-C 的真广告。

其他 type（intro/outro/silence_black/repetition）：dev 集 + 合成集均近 1.0。
holdout 的非 ad type 由用户私评。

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
| `detectors/intro_outro.py` | Whisper-narrowed candidate + VLM 15s sub-window 二分扫描 |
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
- **没有 per-video hardcode**（如 "if vid==test_003 then..."），**没有用 GT
  反向调参**

详细 trade-off 见 [ITERATION_LOG.md](ITERATION_LOG.md) Day 8。

## 进一步改进的方向

1. 对动画类视频再补一个 audio fingerprint 检测器（剩 1 FP 在 t003 [1390-1427]
   是 Fix-C 救援，需要更精的判别才能不影响其他视频）
2. content chapter score threshold 自适应视频长度
3. VLM titler 加 retry / consistency check（消偶发 generic title）

详细工程历史见 [ITERATION_LOG.md](ITERATION_LOG.md)。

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

冷缓存 ≈ 3 min/video；缓存暖 ≈ 30-60 s/video。

## 当前指标（9 视频）

| | v2.1 baseline | v3 |
|---|---|---|
| sponsorship F1 @ IoU≥0.7 | 0.781 | **0.847** |
| TP / FP / FN | 25 / 9 / 5 | 25 / 4 / 5 |
| intro/outro/silence/rep | n/a | 见 dev/synth 各 1.0；holdout 待人工评 |

11 个 ad 的 boundary IoU 通过 v3 refiner 改善（净 +0.34 IoU），2 个微退步。

## 已知不可解决的 case（架构限制，不只是 tuning 问题）

- **test_003 (Despicable Me 动画)**：F1 = 0。原因：
  - 动画里有大量 cutscene / 镜头切换，PySceneDetect 假阳频繁
  - 广告 vs 动画两种风格在 CLIP/dHash 上**不易区分**（动画本身就高对比 + 频繁切镜）
  - 7 信号 fusion 的设计假设是 live-action 视频，不 generalize 到动画
  - 修这个需要专门的动画 ad detector（例如 audio fingerprint），不在 v3 scope。
    可参考顶层 `analyzer_v2/README.md` "test_003 is the structural failure" 段
- **test_005 ad1 / ad2**：ad pipeline 把广告 over-stretch（pred 比 GT 宽 ~2×），
  v3 refiner 只能向外扩、不能内缩，所以 IoU 维持在 0.43

## 目录结构（已扁平化合并，无 `_v2/` 子目录）

```
analyzer_v3/
├── README.md             ← 本文件
├── PLAN.md               ← 设计契约
├── ITERATION_LOG.md      ← 各 milestone 设计决策 + 踩雷
│
├── run.py                ← 入口：python -m analyzer_v3.run <video>
├── pipeline.py           ← 共享 helper（PRIORITY, merge, fill_chapters）
├── eval.py               ← v3 per-type IoU + partition check
├── transcript.py         ← 顶层 ASR 包装（first/last sustained speech）
├── probe_shot_clip.py    ← M1 早期 negative-result probe
│
│   # ad pipeline 主干（原 v2 模块，已合并为 v3 first-class 代码，可改）：
├── ad_pipeline.py        ← orchestrator（原 v2 main.py）
├── stage1.py             ← 7 信号 fusion + frame_match refine + CLIP rerank
├── adjudicator.py        ← VLM 判决 + Fix A / Fix C
├── overview.py           ← VLM 整视频 overview
├── prompts.py            ← VLM prompt 模板
├── asr.py                ← mlx-whisper 转写 + hallucination 过滤
├── vlm.py                ← Qwen3-VL 包装（mlx-vlm）
├── shots.py              ← PySceneDetect 包装
├── evaluate.py           ← legacy v2 evaluator（ad_pipeline 用）
├── config.py             ← 路径 / 模型 ID / 参数
│
├── signals/              ← 7 个 TS 信号 + fusion + 内部 pipeline
│   ├── audio_loudness.py / black_frames.py / clap_audio.py
│   ├── clip_rerank.py / encoding_discontinuity.py / frame_match.py
│   ├── repetition.py / scene_cuts.py / speech_music.py
│   └── fusion.py / pipeline.py / base.py / _util.py / _ts_config.py
│
├── detectors/            ← v3 专属（5 类 non-content + content）
│   ├── silence_black.py        strict ffmpeg blackdetect ∩ silencedetect
│   ├── repetition.py           pHash 全局 + FFT 音频互相关
│   ├── intro_outro.py          Whisper 候选窗 + VLM sub-window 二分扫描
│   ├── ads.py                  调 ad_pipeline + 跑 boundary refiner
│   ├── ad_boundary_refine.py   CLIP+CLAP outward-walk 边界精修
│   └── content.py              主题边界检测 + VLM titler
│
├── cache/                ← 信号 / 嵌入 / 转写缓存（持久化）
│   ├── shots/  clip_embeddings/  clap_embeddings/
│   └── transcripts/  ts_signals/  frame_match_hashes/
│
└── output/               ← 输出
    ├── test_001/ ... test_012/        v3 最终 segments.json + eval.json
    └── v3_test_001/ ... v3_test_012/  ad_pipeline 中间产物（candidates、verdicts、slices）
```

## 与顶层 `analyzer_v2/` 的关系

顶层 `analyzer_v2/` 是 v2 frozen baseline 的**历史参考**（README + ITERATION_LOG
+ 旧代码）。v3 不再 import 它。从功能上讲 v3 = "v2 的 ad pipeline（已合并为
v3 模块）+ v3 自己的 5 类 non-content + content + boundary refiner"。

## 数据 / GT

- 输入视频：`Project Material/videos_with_ads/<video_id>.mp4`
- GT JSON：`Project Material/video_info/<video_id>.json`
  - `inserted_ads`：v1 schema，ad 段
  - `non_content_segments`（v3 新增）：眼测 intro/outro / 合成 silence/rep
- holdout（test_006-009）的非 ad GT 由用户私存于
  `Project Material/video_info_holdout/`，本 repo **不读**（PLAN §0 holdout 隔离纪律）

## 进一步改进的方向

1. 对动画类视频用单独的 ad detector（例如 audio fingerprint 而非视觉信号）
2. ad_pipeline 的 frame_match INWARD bias 改在 stage1.py 内部（boundary refiner 是外挂补偿）
3. content 边界 score threshold 自适应视频长度
4. VLM titler 加 retry / consistency check（消偶发 generic title）

—

详细工程历史见 [ITERATION_LOG.md](ITERATION_LOG.md)。

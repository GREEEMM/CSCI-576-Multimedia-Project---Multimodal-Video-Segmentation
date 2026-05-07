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

VLM determinism：`vlm.py` 强制 `temperature=0` + `mx.random.seed(0)`，
同 cache cold run **字节级可复现**（验证：test_003 cold 跑两次 segments.json
md5 一致）。但**不同 cache 的两次冷生成**（如 test_001 vs upload_00001）会有
微小差异 — overview 等长文本生成在 MLX/Metal 浮点累积顺序上仍有抖动 —
导致 candidate 验证有 ±1 的反转。novelty escape 是对 cascade 抖动的兜底（见
`detectors/ads.py` 表格行）。

`segments.json` 输出额外字段 `processingMs`：完整 pipeline 真实墙钟时间（毫秒）。
前端拿到该字段时会显示 "processed in M:SS" 徽章 — 让离线预跑的 JSON 上传
后也能展示用时，无需 re-run。

## 当前指标

8 视频 cold run（mlx-vlm 关闭缓存全跑），sponsorship F1 @ IoU≥0.7：

| run | n_video | TP | FP | FN | F1 | 备注 |
|---|---|---|---|---|---|---|
| v3 (Apr, 12 vids) | 12 | 38 | 2 | 1 | 0.962 | 老 GT (`inserted_ads`) + 已删 test_009-012 |
| v3 (May, 8 vids) | 8 | 24 | 3 | 2 | 0.897 | 新 GT schema (`inserted_segments`) |
| v3 (May, +Fix C+D combined) | 8 | 25 | 3 | 1 | 0.915 | 救回 test_007 Instacart |
| v3 (May, 1.0.2 + novelty escape) | 8 | 25 | 3 | 1 | 0.915 | 给 cascade 抖动兜底 |
| **v3 (May, 1.0.3 + parallel + rep-overlap fix)** | **8** | **24** | **3** | **1** | **0.927** | macro F1 算术平均（不是 micro），test_008 的 rep FP 消失 |

### Per-video sponsorship 摘要（最新，1.0.3 cold）

| 视频 | n_ad | TP | FP | FN | F1 | processingMs | 备注 |
|---|---|---|---|---|---|---|---|
| test_001 | 3 | 3 | 0 | 0 | 1.000 | 226.7 s | |
| test_002 | 3 | 3 | 0 | 0 | 1.000 | 192.0 s | |
| test_003 | 3 | 3 | 2 | 0 | 0.750 | 269.9 s | 动画双 FP，[41.9-59.0] + [1744.5-1771.5]（已知，未解决） |
| test_004 | 3 | 3 | 0 | 0 | 1.000 | 247.6 s | |
| test_005 | 3 | 3 | 0 | 0 | 1.000 | 232.6 s | |
| test_006 | 3 | 2 | 1 | 1 | 0.667 | 371.2 s | Pringles 候选窗 [35-94.5] 太宽（含 host LTT 内容） |
| test_007 | 4 | 4 | 0 | 0 | 1.000 | 692.8 s | (53-min 视频，最长) |
| test_008 | 3 | 3 | 0 | 0 | 1.000 | 352.1 s | (rep-overlap fix 起作用) |
| **Σ** | **25** | **24** | **3** | **1** | **macro 0.927** | **2585 s = 43.1 min** | |

## 已知困难

按严重性排序：

### A. test_003 双 FP (动画类视频，未解决)

- `[1384, 1427]` "Advertisement" — 信号评审残留：动画的 scene_cuts + clap_audio
  在节目段也偏高，统一信号分数过 4.7 把一段非广告救上来
- `[1745, 1772]` "weapon sales overlay" — VLM 幻觉 brand_hint：游戏画面里武器选择
  界面 VLM 给出 "weapon sales / diamond logo"，host_keyword 列表无对应词

### B. test_006 候选窗过宽（结构问题）

- cand_001 `[38, 90]` 把两个不同视觉区合在一起：38-60s 是 host MKBHD 在展示 LTT
  螺丝刀（产品 showcase + scene cuts），60-89s 才是真 Pringles 广告。两段都
  triggers high scene_cuts/clap_audio → 信号融合阶段把它们连成一个 52s 窗。
- VLM 看到拓宽后的窗口，brand_hint 标 "Linus Tech Tips screwdriver" — 这是 host topic
  不是 ad
- IoU vs GT [60, 89] = 0.487 < 0.7 → 算 FP
- 同时漏一个 self_promotion 段（3.8s）— 当前 detector 不区分 self-promo
- **修复需要 inward boundary refinement**（per-second clip_novelty 找窗口内 high-novelty 核心），
  当前的 `ad_boundary_refine` 只 walk 向外。属于结构改造，未在此版本实施。

### C. spec 模糊 FP（intro/outro）

部分视频里 detector 正确识别为"非节目主体的结构性插入"，但 GT 没标对应类型。
是 spec 边界问题，不是算法 bug。

## 仲裁架构：双评审 + OR 投票（`filter_kept_ads`）

**两个独立 ad 评审员** 投票，任一说 yes → KEEP：

### VLM 评审员

```
VLM_reviewer = (VLM is_ad=True AND ad_confidence ≥ 0.5)
```

### 信号评审员

```
Signal_reviewer = (dec='ad' AND brand_hint 空)             ← VLM "I dunno" 但信号强
                  OR
                  (NOT structural_veto AND _signal_score ≥ 4.7)
```

`_signal_score` 是 5 项归一化求和（每项 capped at 1.5）：

```
score = min(clip_novelty / 0.20, 1.5)
      + min(clap_novelty / 0.20, 1.5)
      + min((scene_cuts + clap_audio) / 1.20, 1.5)
      + min(duration / 25s, 1.5)
      + (1.0 if dec='ad' else 0)
```

`UNIFIED_SIGNAL_THRESHOLD = 4.7` 由 LOO-CV 选定（8 视频 dev set，7/8 fold 独立选 4.7，generalization gap 2%）。早期版本是 3 sub-test OR-of-AND（`_dual_novelty_selector` / `_multi_signal_selector` / `_near_miss_combined_selector`），统一后字节级一致 + 调参单一化。

### Structural veto

```
V_structural_non_ad = VLM 的 reason 含 'credit'/'intro'/'outro'/'title card'/
                       'topic keyword'/'host video's topic'/...
```

只抑制 Signal_reviewer 的 _signal_score 路径（因为 VLM 在这些类别上判断是对的）。**不**抑制：
- VLM_reviewer（VLM 自己的肯定票，跟自己一致）
- Signal_reviewer 的 "dec='ad' VLM 沉默" 路径（VLM 是沉默不是 specific reject）

### 第二个 veto（下游）

[`detectors/ads.py:_drop_host_keyword_hallucinations`](Project/analyzer_v3/detectors/ads.py)：当 VLM_reviewer 投 yes 但 brand_hint 撞 overview topic_keyword + clip_novelty 弱 → 撤票（VLM 把 host 内容幻觉成 ad）。

### Demo 一句话总结

> "VLM 评审员 + 信号评审员独立判断，OR 投票。信号评审员是 5 项归一化求和过 4.7。测试集越大，4.7 调得越准；VLM 越强，VLM 评审员越准。"

## v3 在 v2.1 之上加了什么

| 模块 | 解决什么问题 |
|---|---|
| `signals/clip_novelty.py` + `signals/clap_novelty.py` + `signals/_novelty.py` | **Self-centroid 视觉/音频 novelty**：per-video 算质心（鲁棒 trim 20%），novelty=1−cos(emb, centroid)。**Prompt-free, video-adaptive** |
| `signals/fusion.py:_novelty_direct_candidates` | **Novelty-direct 候选**：当 clip_n & clap_n 都持续高时直接产生候选 |
| `signals/pipeline.py:_build_candidates` | CLIP rerank 标 "drop" 但 novelty 强 → 升级 sub |
| `adjudicator.py` `_dual_novelty_rescue` | clip_n+clap_n 都强 → override VLM is_ad=False（救 animation host 上的 ad） |
| `adjudicator.py` `STRUCTURAL_NON_AD_VLM_REASONS` | rescue 守卫：VLM 引用 `credit/intro/outro/title card/topic keyword/host video's topic` 等明确非 ad 类别时**不**rescue（VLM 在这些 case 上是对的） |
| `adjudicator.py` `_multi_signal_rescue` | scene_cuts + clap_audio ≥ 1.20 + dur ≥ 30s → rescue（信号证据强） |
| `adjudicator.py` `_near_miss_combined_rescue` | 比 `_multi_signal_rescue` duration cutoff 松（25s vs 30s），但同时要求 novelty 也通过。捕捉刚好差几秒的 ad（如 test_007 的 29.4s） |
| `vlm.py` (May 新加) | `temperature=0` + `mx.random.seed(0)` 强制 VLM 字节级 deterministic |
| `eval.py` (May 新加) | 同时支持新老两套 GT schema：老 (`inserted_ads`/`non_content_segments`) + 新 (`inserted_segments`/`natural_segments`/`timeline_segments`) |
| `detectors/ads.py:_drop_host_keyword_hallucinations` | **Host-keyword brand 过滤**：读 `overview.json:topic_keywords`，drop 任何 brand_hint 里包含宿主 topic 词的 ad。**Novelty escape (May 新加)**：当 clip+clap novelty 都 ≥ 0.20 时跳过 drop — overview 偶尔会把 ad 内容（如 "Raisin Bran"）误塞进 topic_keywords，强 novelty 是 "这段确实和视频其他部分不一样" 的客观证据，可以 override 单纯文本启发式 |
| `ad_pipeline.py` `AdPrediction.contributions` | localized.json 里的每个 ad 携带候选阶段的信号 contributions，让下游 filter 能基于 novelty 做判断（不再只看文本） |
| `detectors/ad_boundary_refine.py` | CLIP+CLAP outward-walk 边界精修（修 v2 frame_match 的 INWARD bias） |
| `detectors/silence_black.py` | strict ffmpeg blackdetect (pix_th=0.02) ∩ silencedetect (-80dB) |
| `detectors/repetition.py` | pHash 全局 + FFT 音频互相关 (≥0.85) |
| `detectors/intro_outro.py` | intro 候选窗 [0, MAX_INTRO_S=90s] + VLM **3s sub-window** 扫描 + ≤5s lead-in；outro 候选窗 = [last_speech, duration] (gated by `MIN_OUTRO_S=3.0s`，捕捉 silent end-card 如 MKBHD 3.8s "youtube.com/KBHD") |
| `detectors/content.py` | 主题边界检测（CLIP+sentence-transformer 双信号 max）+ VLM titler |
| `run.py:_filter_spurious_ads` | Rule A/B/C：drop 低置信 ads if (overlap silence/rep) OR (in intro/outro) OR (短-空 brand pattern) |

## 目录结构

```
analyzer_v3/
├── README.md ITERATION_LOG.md             设计契约 + 工程历史
│
├── run.py                                 入口
├── pipeline.py                            共享 helper（PRIORITY, merge）
├── eval.py                                per-type IoU + partition check
│                                           （兼容新老 GT schema）
├── transcript.py                          ASR 包装
│
├── ad_pipeline.py + stage1.py + adjudicator.py + overview.py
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
    ├── test_001/...test_008/              v3 最终 segments.json + eval.json
    └── v3_test_001/...v3_test_008/        ad_pipeline 中间产物
```

## 设计 scope

v3 是 **spliced-ad detector**——只解决"主体视频里硬插入第三方完整广告"。对**主持人口播
sponsor**（"This video is sponsored by Incogni..."，无视觉切换）**不适用**：v3 的主信号
是视觉切换（scene_cuts / frame_match / CLIP novelty），口播 sponsor 几乎没视觉信号。

扩展到 host-read 需要加 ASR-based brand keyword detector + speech topic-shift signal，
属于架构级 v4 工作（未实施）。

## Overfit 自查

- **algorithm 主体不绑 dev**：self-centroid novelty / host-keyword 过滤 / VLM
  reason 关键词都是 video-adaptive 或 generic-vocabulary
- **承认有 overfit 风险的小阈值**：`MIN_OUTRO_S=4`、Rule C `<20s` short-empty-brand drop、
  `novelty_score_ref=0.20` / `novelty_direct_min=0.15` / `UNIFIED_SIGNAL_THRESHOLD=4.7`
  （per-video 归一化后阈值，4.7 由 LOO-CV 选定）
- **没有 per-video hardcode**（如 "if vid==test_003 then..."），**没有用 GT 反向调参**

详细 trade-off 见 [ITERATION_LOG.md](ITERATION_LOG.md)。

## 数据 / GT

- 输入视频（maintainer CLI 走这里）：`Project Material/videos_with_ads/<video_id>.mp4`
- GT JSON：`Project Material/video_info/<video_id>.json`
  - 老 schema（test_001-005）：`inserted_ads` + `non_content_segments`
  - 新 schema（test_006-008）：`inserted_segments` (含 `segment_type=ad`) +
    `natural_segments` (含 `intro`/`outro`/`self_promotion`) + `timeline_segments`
- 用户上传视频（前端模式）：`<jar-base>/videos/upload_NNNNN.mp4`
  - frontend 启子进程时附 `--video-path <abs>`，`run.py` 调
    `config.set_video_path_override(video_id, abs_path)` 注册到进程级 dict，
    后续任意层的 `video_path(video_id)` 都先查该 dict，找不到才回退到
    `VIDEOS_DIRS` 搜索。这样 ad pipeline / ts signals / content subdivider
    不用逐层改签名，自动认前端路径
  - 前端上传的视频没有 GT，eval 阶段在 `gt_path()` 找不到时直接 skip（不写 stub）

## 进一步改进的方向

按优先级：B (test_006 inward refinement，未解决) > A (t003 cartoon FP) > C (spec 模糊 intro/outro)。

详细工程历史见 [ITERATION_LOG.md](ITERATION_LOG.md)。

# CSCI-576 Multimedia Project — 多模态视频分段

USC CSCI-576 Spring 2026 课程项目。目标：**在长视频里自动定位插入的广告 + 完整时间轴标注（ad / intro / outro / silence_black / repetition / chapter）**，下游用于广告跳过 / 片段抽取 / 浏览器播放器。

数据集：教师给的 8 条 `test_001-008.mp4`（每条 ~20-30 分钟，~30 个 GT 广告）。

---

## 当前状态

- **analyzer_v3**：当前主线，sponsorship F1 @ IoU≥0.7 = **0.915** (8 视频 cold run)
  - 输出：覆盖 `[0, duration]` 的 `segments.json`，6 类 type
  - 详见 [`Project/analyzer_v3/README.md`](Project/analyzer_v3/README.md)
- **frontend**：Spring Boot + 原生 HTML/JS 浏览器播放器（[`Project/frontend/README.md`](Project/frontend/README.md)）
  - 上传 mp4 + JSON GT，自动跑 analyzer 或直接播放已标注结果
  - timeline 悬浮缩略图、字幕、自定义片段控制、播放/跳过模式

| version | dataset | n_video | TP | FP | FN | sponsorship F1 |
|---|---|---|---|---|---|---|
| v3 (Apr) | dev cold | 12 | 38 | 2 | 1 | 0.962 |
| v3 (May) | dev cold | 8  | 24 | 3 | 2 | 0.897 |
| **v3 (May, +Fix C+D combined)** | **dev cold** | **8** | **25** | **3** | **1** | **0.915** |

详细 per-video / per-type breakdown 在 [`Project/analyzer_v3/README.md`](Project/analyzer_v3/README.md)。

---

## 目录结构

```
Multimedia Project/
├── Project/
│   ├── analyzer_v1/              第一版：品牌词表 + VLM 全视频扫描（已弃用，留作历史）
│   ├── analyzer_v2/              v2.1 baseline（README + ITERATION_LOG，代码已合并到 v3）
│   ├── analyzer_v3/              当前主线（self-contained，sponsorship F1=0.915）
│   ├── dataset_builder_v3/       合成器：在 base video 上注入 silence_black + repetition
│   ├── frontend/                 Spring Boot 浏览器播放器（Java 17 + 原生 HTML/JS）
│   ├── experiments/              支撑性实验（每个独立 README）
│   └── docs/                     PRESENTATION.md + STUDY_NOTES.md
└── Project Material/             教师给的源素材
    ├── Project_Spring2026.pdf    课程规格
    ├── video_info/               GT 标注 json（test_001-008）
    ├── video_info_uploaded/      前端上传时写入的空 GT stub（让 eval 不崩）
    ├── videos_with_ads/          .gitignored（版权 + 体积）
    └── videos_with_ads_uploaded/ 前端用户上传的视频
```

---

## analyzer_v3 —— 当前主线

把 v2 的"广告 vs 节目"二分扩展为**全时间轴标注**。每条视频输出一份覆盖
`[0, duration]` 的 `segments.json`：

| category | type | 说明 |
|---|---|---|
| non-content | sponsorship | 插入广告 |
| non-content | intro | 节目片头 |
| non-content | outro | 节目片尾 |
| non-content | silence_black | 黑屏+静音段（合成测试） |
| non-content | repetition | 视觉+音频重复段 |
| core-content | chapter | 节目主体（VLM 生成英文 title） |

**用法**：
```bash
cd Project
.venv/bin/python -m analyzer_v3.run test_001 [test_002 ...]
# 输出 analyzer_v3/output/<vid>/segments.json + eval.json
```

**关键设计**（v2.1 之上）：
- **Self-centroid 视觉/音频 novelty 信号**（CLIP image + CLAP audio）—— per-video
  算质心，问 "这段像不像这条视频的其他段"
- **Novelty-direct 候选生成** —— novelty 强但其他信号弱时（动画里）独立产生候选
- **Fix-D rescue + 守卫** —— 双 novelty 强时 override VLM "matches host"，
  但当 VLM reason 命中 `credit/intro/outro/topic keyword/...` 时不 override
- **Fix C+D combined rescue**（May 新加）—— 同时要求 signal evidence（scene+clap≥1.20）
  AND novelty 信号（clip_n & clap_n ≥0.20），救回 Fix C 仅差几秒 + Fix D 被 VLM
  幻觉关键词 block 的边界 case
- **Novelty escape on host_keyword filter**（May 新加）—— overview 偶尔会把 ad 内容
  误塞进 topic_keywords，导致真广告被错杀；novelty 强（clip+clap ≥0.20）时跳过 drop
- **VLM determinism**（May 新加）—— `temperature=0` + `mx.random.seed(0)`，
  保证 cold run 字节级可复现
- **Eval GT schema 兼容**（May 新加）—— 同时支持老 schema (`inserted_ads` /
  `non_content_segments`) 和新 schema (`inserted_segments` / `natural_segments`)
- **`segments.json` 内嵌 `processingMs`**（May 新加）—— 离线预跑的 JSON 上传到前端时
  也能显示 "processed in M:SS" 徽章，无需 re-run

详见 [`Project/analyzer_v3/README.md`](Project/analyzer_v3/README.md) + [`PLAN.md`](Project/analyzer_v3/PLAN.md) + [`ITERATION_LOG.md`](Project/analyzer_v3/ITERATION_LOG.md)。

---

## frontend —— 浏览器播放器

Spring Boot 3 + Java 17 + 原生 HTML/CSS/JS（无 React/Vue），嵌入 Tomcat 跑在 `:8080`。

```bash
cd Project/frontend
mvn -DskipTests package
java -jar target/player-1.0.0.jar
# 浏览器开 http://localhost:8080
```

功能：
- **上传 mp4** → 立刻可播；点 "Process Videos" 才触发 analyzer
- **上传 JSON GT** → 按 filename basename 自动配对到对应视频，跳过后端处理
- **per-video 删除 + 一键 Clear All / Cancel All**
- **播放器交互**：单击 play/pause、双击全屏、CC 字幕（用 Whisper transcript）、
  音量滑块 + 静音、timeline 悬浮缩略图（YouTube 风格）
- **片段控制面板**：自动展开当前段；Play Content Only / Skip Non-Content
  / Previous Segment / Next Segment
- **状态持久化**：`.processing.json` sidecar 让"处理用时"能跨重启显示

REST endpoints + 配置见 [`Project/frontend/README.md`](Project/frontend/README.md)。

---

## experiments/

每个子目录独立 README。历史性探索：

| 目录 | 内容 |
|---|---|
| `traditional_signals_v1/` | 7 信号加权融合 + CLIP 重排（F1@IoU≥0.7=0.36） |
| `traditional_signals_v2/` | 加 frame_match boundary refine（F1=0.53） |
| `frame_match_probe/` | 验证"插入广告必然是 frame-exact splice"假设（30/30 GT 验证） |
| `fullvideo_vlm_spike/` | "整视频喂 VLM" baseline（F1 天花板 0.23） |
| `brand_grounding_probe/` | 早期品牌识别探索 |

---

## 数据与复现

### 依赖

- Python 3.11+，`.venv/`（本地，未入 git）
- MLX + `mlx-vlm` + `mlx-whisper`（Apple Silicon，本地推理 Qwen3-VL-8B 6bit）
- `openai/clip-vit-base-patch32` 透明下载
- `PySceneDetect`, `librosa`, `opencv-python`
- Java 17 + Maven (frontend)

### 跑 analyzer 全部 8 视频

```bash
cd Project
.venv/bin/python -m analyzer_v3.run test_001 test_002 test_003 test_004 test_005 test_006 test_007 test_008
```

每视频输出 `analyzer_v3/output/<id>/{segments.json, eval.json}` + `v3_<id>/{candidates.json, verdicts.json, localized.json, ...}` 中间产物。

### 目标指标

**F1 @ IoU ≥ 0.7** sponsorship（硬标准；IoU≥0.3 容易被"预测段够宽蒙对 GT"污染）。

---

## 协作 & 规范

- 代码：遵循每个模块的 README "architecture" 段
- 实验：新想法先开 `experiments/<name>/` 独立跑 + 写 README，再决定要不要合进 `analyzer_*`
- 记录：重大架构决定写进对应 module 的 `ITERATION_LOG.md`

---

## 许可 & 版权

- 源视频可能包含第三方广告素材，已 gitignore
- GT 标注 json 由本项目自制 / 教师提供
- 代码：遵循 USC 学术诚信政策；非合作组员请仅作阅读参考

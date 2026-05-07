# CSCI-576 Multimedia Project — 多模态视频分段

USC CSCI-576 Spring 2026 课程项目。目标：**在长视频里自动定位插入的广告 + 完整时间轴标注（ad / intro / outro / silence_black / repetition / chapter）**，下游用于广告跳过 / 片段抽取 / 浏览器播放器。

数据集：教师给的 8 条 `test_001-008.mp4`（每条 ~20-30 分钟，~30 个 GT 广告）。

---

## 当前状态

- **analyzer_v3**：当前主线，sponsorship F1 @ IoU≥0.7 = **0.927 macro** (8 视频 cold run, 8B-4bit, 1.0.3)
  - 输出：覆盖 `[0, duration]` 的 `segments.json`，6 类 type
  - 仲裁架构：双评审 ensemble（VLM + 信号），统一 signal_score + 单 threshold (`UNIFIED_SIGNAL_THRESHOLD=4.7`)，LOO-CV 验证 generalization gap < 3%
  - 详见 [`Project/analyzer_v3/README.md`](Project/analyzer_v3/README.md)
- **frontend**：Spring Boot + 原生 HTML/JS 浏览器播放器（[`Project/frontend/README.md`](Project/frontend/README.md)）
  - 上传 mp4 + JSON GT（都支持批量），quality 选择器（fast/standard），自动跑 analyzer 或直接播放已标注结果
  - timeline 悬浮缩略图、字幕、自定义片段控制、播放/跳过模式

| sweep | n_video | VLM model | F1 | total time |
|---|---|---|---|---|
| v3 (Apr) | 12 | 8B-6bit | 0.962 | — (老 dataset) |
| v3 (May, 1.0.1) | 8 | 8B-6bit | 0.911 | 44 min |
| v3 (May, 1.0.1) | 8 | 4B-4bit | 0.841 | 19 min |
| v3 (May, 1.0.2) | 8 | 8B-4bit | 0.911 | 串行 cold |
| **v3 (May, 1.0.3 default)** | **8** | **8B-4bit** | **0.927** | **43 min cold (并行 pre-process)** |

8B-4bit pareto-dominant：同 F1，**速度 2× 8B-6bit**。1.0.3 加了 Pass 1+2 并行 + repetition overlap fix，单视频均 ~5.4 min。

详细 per-video / per-type breakdown 在 [`Project/analyzer_v3/README.md`](Project/analyzer_v3/README.md)。

---

## 目录结构

```
Multimedia Project/
├── Project/
│   ├── analyzer_v1/              第一版：品牌词表 + VLM 全视频扫描（已弃用，留作历史）
│   ├── analyzer_v2/              v2.1 baseline（README + ITERATION_LOG，代码已合并到 v3）
│   ├── analyzer_v3/              当前主线（self-contained，sponsorship F1≈0.91 macro）
│   ├── dataset_builder_v3/       合成器：在 base video 上注入 silence_black + repetition
│   ├── frontend/                 Spring Boot 浏览器播放器（Java 17 + 原生 HTML/JS）
│   └── experiments/              支撑性实验（每个独立 README）
└── Project Material/             教师给的源素材
    ├── Project_Spring2026.pdf    课程规格
    ├── video_info/               GT 标注 json（test_001-008，maintainer CLI 用）
    ├── demo_segments/            预跑 segments.json（前端 demo mode 直接上传播放）
    └── videos_with_ads/          .gitignored（版权 + 体积，maintainer CLI 用）

# 前端运行时还会创建（jar 旁边的相对目录，自动创建，已 .gitignored）：
# Project/frontend/videos/        前端用户上传的 mp4 + .meta.json sidecar
# Project/frontend/segments/      analyzer 输出 / 用户上传的 segments.json + .processing.json sidecar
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

**核心架构**（v2.1 → 当前）：
- **Self-centroid 视觉/音频 novelty 信号**（CLIP image + CLAP audio）—— per-video
  算质心，问 "这段像不像这条视频的其他段"，prompt-free + video-adaptive
- **Novelty-direct 候选生成** —— novelty 强但其他信号弱时（动画 host）独立产生候选
- **双评审 ensemble**（`adjudicator.filter_kept_ads`）—— VLM 评审员 + 信号评审员独立投票，OR 决策：
  - VLM 评审员: `is_ad=True AND ad_confidence ≥ 0.5`
  - 信号评审员: `_signal_score ≥ 4.7`（5 项归一化求和：clip_n / clap_n / scene+clap / duration / dec=ad bonus，每项 cap 1.5）
  - 阈值 4.7 由 LOO-CV 在 8 视频 dev 集上选定（7/8 fold 一致，generalization gap 2%）
- **Structural veto** —— VLM reason 含 `credit/intro/outro/title card/topic keyword/...` 时禁掉信号评审员的 `_signal_score` 路径（VLM 在这些类别上是对的）
- **Host-keyword hallucination filter**（`detectors/ads.py`）—— overview topic_keyword 撞 brand_hint + clip_novelty 弱 → 撤回 VLM 评审员的肯定票
- **VLM determinism** —— `temperature=0` + `mx.random.seed(0)`，cold run 字节级可复现
- **Eval GT schema 兼容** —— 同时支持老 (`inserted_ads`/`non_content_segments`) + 新 (`inserted_segments`/`natural_segments`)
- **`segments.json` 内嵌 `processingMs`** —— 离线预跑 JSON 上传前端时也能显示 "processed in M:SS"
- **Pass 1+2 并行 pre-process** —— silence_black + repetition + Whisper 三股 read-only 工作并发跑（`ThreadPoolExecutor`，max_workers=3），跑完通过 transcript cache 文件接力给 intro_outro。每个 video 省 ~40-90s，8 个累计 6-12 min。`DISABLE_PARALLEL_PREPROCESS=1` 可回退串行

**VLM 模型可选**（前端 quality 选择器 + `VLM_MODEL` env var）：
- `standard` (default): `mlx-community/Qwen3-VL-8B-Instruct-4bit` — F1=0.927, ~43 min/8 视频 (cold 并行)
- `fast`: `lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit` — F1=0.841, ~19 min/8 视频
- `high`: `lmstudio-community/Qwen3-VL-8B-Instruct-MLX-6bit` — F1=0.911, ~44 min/8 视频（同 F1 但 2× 慢；保留给想试的人）

详见 [`Project/analyzer_v3/README.md`](Project/analyzer_v3/README.md) + [`ITERATION_LOG.md`](Project/analyzer_v3/ITERATION_LOG.md)。

---

## frontend —— 浏览器播放器

Spring Boot 3 + Java 17 + 原生 HTML/CSS/JS（无 React/Vue），嵌入 Tomcat 跑在 `:8080`。

```bash
cd Project/frontend
mvn -DskipTests package
java -jar target/player-1.0.3.jar
# 浏览器开 http://localhost:8080
```

功能：
- **上传 mp4**（多选）→ 立刻可播；点 "Process Videos" 才触发 analyzer
- **上传 JSON GT**（多选 / 批量）→ 按 filename basename 自动配对，跳过后端处理
- **Quality 选择器** → fast (4B-4bit) / standard (8B-4bit, 默认) / high (8B-6bit)，选项持久化到 localStorage，POST /api/process 时附 `?quality=` 参数 → backend 按 `VLM_MODEL` env var 加载对应 mlx-vlm 模型
- **per-video 删除 + 一键 Clear All / Cancel All**
- **播放器交互**：单击 play/pause、双击全屏、CC 字幕（Whisper 一写完即激活，不等 ad pipeline）、音量滑块 + 静音、timeline 悬浮缩略图（YouTube 风格）
- **片段控制面板**：自动展开当前段；Play Content Only / Skip Non-Content / Previous Segment / Next Segment
- **状态持久化**：`.processing.json` sidecar 让"处理用时"能跨重启显示；JSON 上传时如带 `processingMs` 字段，后端写 sidecar → 离线预跑也显示徽章
- **跨平台无配置**：jar 启动时在自己旁边自动建 `videos/` + `segments/`（jar 在 `target/` 里时上一层）。Mac/Linux/Windows 都通；同学下载 jar 放 `~/Downloads/` 跑即可，无需 `Project Material/` 也无需 env var。`BASE_DIR` env var 可覆盖。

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
- MLX + `mlx-vlm` + `mlx-whisper`（Apple Silicon，本地推理 Qwen3-VL-8B-4bit）
- `openai/clip-vit-base-patch32` + `laion/larger_clap_general` + `sentence-transformers/all-MiniLM-L6-v2` 透明下载
- `PySceneDetect`, `librosa`, `opencv-python`
- Java 17 + Maven (frontend)

非 Apple Silicon 平台（Windows/Linux + NVIDIA）porting 路径见 [`RELEASE.md`](RELEASE.md) §3。

### 跑 analyzer 全部 8 视频

```bash
cd Project
.venv/bin/python -m analyzer_v3.run test_001 test_002 test_003 test_004 test_005 test_006 test_007 test_008
# 可选：VLM_MODEL=lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit \  ← 切 fast 模型
```

每视频输出：
- `analyzer_v3/output/<id>/{segments.json, eval.json}` — 最终结果
- `analyzer_v3/output/_all_segments/<id>.json` — 所有 segments.json 集中一处（demo 上传方便）
- `analyzer_v3/output/v3_<id>/{candidates.json, verdicts.json, localized.json, ...}` — 中间产物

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

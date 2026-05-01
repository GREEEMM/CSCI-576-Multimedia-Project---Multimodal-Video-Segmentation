# CSCI-576 Multimedia Project — 多模态视频分段

USC CSCI-576 Spring 2026 课程项目。目标：**在长视频里自动定位插入的广告段，返回
精确的起止时间**，下游用于广告跳过 / 片段抽取。

数据集：教师给的 5 条视频 + 我们自己用 `dataset_builder/` 合成的 4 条，共
**9 条测试视频 / 30 个 GT 广告**。每条视频 ~20-30 分钟。

---

## 当前状态（2026-04-30, Day 9）

- **analyzer_v3 已上线**，12 视频 cold-run sponsorship F1 @ IoU≥0.7 = **0.962**（recall=100%, 38/38）
  - 输出：完整时间轴标注 segments.json，6 类 type（sponsorship / intro / outro /
    silence_black / repetition / chapter）
  - intro detector Day 9 重写：删 first_sustained_speech 上限 + 5s sub-window + lead-in 修复
  - run.py Rule B：sponsor FP 落入 intro/outro 自动 drop，不再抢边界
  - v2 整包已**合并入 v3 first-class 模块**，self-contained
  - 详见 [`Project/analyzer_v3/README.md`](Project/analyzer_v3/README.md)
- analyzer_v2（顶层）只剩 README + ITERATION_LOG，作历史参考

| version | dataset | n_video | TP | FP | FN | sponsorship F1 | 备注 |
|---|---|---|---|---|---|---|---|
| v2.1 baseline | dev | 9 | 25 | 9 | 5 | 0.781 | 7 信号 fusion + FM refine + VLM |
| v3 Day 8 | dev cold | 12 | 38 | 4 | 1 | 0.938 | + self-centroid novelty + Fix-D + 关键词守卫 |
| **v3 Day 9** | **dev cold** | **12** | **38** | **2** | **1** | **0.962** | + intro 重写 + Rule B midpoint |
| v3 Day 9 | dev warm-best | 9 | 29 | 1 | 0 | 0.983 | 同算法 + 暖缓存（VLM 抖动上限）|
| v3 Day 10 | spl cold | 5 | 7 | 18 | 1 | 0.424 | spliced 真实 commercials → real-world hosts；recall 87.5% |
| v3 Day 10 | ext cold | 10 | 1 | 45 | 18 | 0.030 | host-read sponsors，**v3 不适用**（已写入 limitation）|

其它 type（dev cold, 12 视频）：intro F1=0.769（recall=100%, FP 全是 spec 模糊）/ outro F1=0.800 / silence_black, repetition 均 1.000。

**generalization 真相**：v3 的 spliced ad **detection** generalize 良好（spl recall 87.5%，
mean IoU on TPs = 0.92），但 **discrimination from real-world host noise** 不 generalize
——dev 集 TED 视觉单一无 FP，real-world host 视觉 busy 触发大量 VLM 误判。host-read
sponsor 直接是 v3 不解决的问题（设计 scope 之外）。详见 [`Project/analyzer_v3/README.md`](Project/analyzer_v3/README.md) §S。

---

## 目录结构

```
Multimedia Project/
├── Project/
│   ├── analyzer_v1/              第一版：品牌词表 + VLM 全视频扫描（已弃用）
│   ├── analyzer_v2/              v2.1 frozen baseline（README + ITERATION_LOG，
│   │                              代码已合并到 v3）
│   ├── analyzer_v3/              当前主线（self-contained, sponsorship F1=0.962 cold / 0.983 warm-best）
│   ├── experiments/              支撑性实验（每个都有自己的 README）
│   ├── dataset_builder/          老的合成器（已弃用）
│   └── dataset_builder_v3/       新合成器（silence_black + repetition 注入）
└── Project Material/             教师给的源素材
    ├── Project_Spring2026.pdf    课程规格
    ├── video_info/               GT 标注 json（9 条原视频 + 3 条合成）
    └── videos_with_ads/          .gitignored（版权 + 体积）
```

---

## analyzer_v1 —— 品牌词表 + 全视频 VLM

**策略**：用品牌词表（`Coca-Cola`, `iPhone`, `Toyota` …）驱动 VLM 在 chunk 里扫描
广告，模板类提示 + 后处理。

**问题**（诊断后写进 `analyzer_v1/README.md`）：
- 品牌词表 **过拟合测试集**（`Doritos`, `Arby's` 出现在 prompt 里）
- IoU 分布偏松：F1@IoU≥0.3 = 0.75 但 F1@IoU≥0.7 = **0.36**，很多 TP 靠"预测段够宽蒙住 GT"
- 边界误差 ±30-50s，L2 CLIP 重排改不动边界

**废弃**：架构有价值但 prompt 路线不可持续，迁移到 v2 的时候**去掉了所有品牌词**。

---

## analyzer_v2 —— 7 信号 + FM refine + VLM 判决（当前冻结）

**架构**（自包含，不依赖 `experiments/`）：

```
Stage 1: 7 个规则信号（scene_cuts / audio_loudness / black_frames /
          repetition / speech_music / encoding_discontinuity / clap_audio）
         加权融合 → 阈值分段 → Layer 1.5 frame_match 边界 refine
         → CLIP 重排给 {ad, sub, drop} → Stage 1 保留 {ad, sub}

Stage 2a: 整视频稀疏采样喂给 Qwen3-VL，产出结构化 overview（video_type /
           main_topic / topic_keywords / expected_non_content）

Stage 2b/c: 每个候选 clip + overview + 规则证据 → Qwen3-VL 判 is_ad
            + Fix A（VLM 说"不知道"时信 TS）+ Fix C（多信号强时救回）

输出: segments.json（v1 schema：ad 段 vs core-content 段）
```

**冷跑（9 视频，缓存清空）**：
- 总耗时 **1255 s = 20.9 min**（中位数 132 s / 视频）
- F1 @ IoU ≥ 0.3 = 0.844
- **F1 @ IoU ≥ 0.7 = 0.781**（设计目标）
- TP @ IoU ≥ 0.5 / 0.7 / 0.8 = 25 / 25 / 21 (out of 30)
- 匹配 IoU 中位数 = 0.775

**迭代过程**见 `analyzer_v2/ITERATION_LOG.md`（4 个 Day，13 条 Lesson）。

**已知问题**：
- `test_003` 在 IoU≥0.7 下 **recall = 0/3**（动画片 + 长节奏 + FM 对比度低，三路同时塌陷）
- 整体 F1=0.78 其实是其他 8 个视频（合计 F1≈0.91）被 t003 拖下来的

---

## analyzer_v3 —— 当前主线（self-contained, sponsorship F1=0.962 cold-run / 0.983 warm-best）

把 v2 的 "ad vs core-content 二分" 扩展为**全时间轴标注**，每条视频输出一份覆盖
[0, duration] 的 segments.json：

| category | type | 说明 |
|---|---|---|
| non-content | sponsorship | 插入广告 |
| non-content | intro | 节目片头（logo / 主题音乐 / 标题卡） |
| non-content | outro | 节目片尾（致谢 / credits） |
| non-content | silence_black | 黑屏+静音段（合成测试） |
| non-content | repetition | 视频内视觉+音频重复段 |
| core-content | chapter | 节目主体（VLM 生成英文 title） |

**用法**：
```bash
cd Project
.venv/bin/python -m analyzer_v3.run test_001 [test_002 ...]
# 输出 analyzer_v3/output/<vid>/segments.json + eval.json
```

**关键设计**（v2.1 之上）：
- **Self-centroid 视觉/音频 novelty 信号**（CLIP image + CLAP audio）—— per-video
  算质心，问 "这段像不像这条视频的其他段"，prompt-free + video-adaptive
- **Novelty-direct 候选生成** —— novelty 强但其他信号弱时（动画里）独立产生候选
- **Fix-D rescue + 守卫** —— 双 novelty 强时 override VLM "matches host"，
  但当 VLM reason 命中 `credit/intro/outro/topic keyword/...` 时不 override
- **Host-keyword brand 过滤** —— VLM 把动画里 "NBC Jumbotron with Minions" 标
  is_ad=True 时，发现 brand_hint 包含宿主 topic_keyword（"Minions" / "LASER"）
  就 drop（per-video 自动 keyword）
- **CLIP+CLAP 边界 outward-walk** —— 修 v2 frame_match 的 INWARD bias

详见 [`Project/analyzer_v3/README.md`](Project/analyzer_v3/README.md) + [`PLAN.md`](Project/analyzer_v3/PLAN.md) + [`ITERATION_LOG.md`](Project/analyzer_v3/ITERATION_LOG.md)（8 个 Day 完整迭代记录）。

---

## experiments/ —— 四个封闭实验

每个子目录都有自己的 README 详述动机、方法、结论。

### `traditional_signals_v1/`
7 信号加权融合 + CLIP 重排的首次实现。**F1@IoU≥0.7 = 0.36**。识别出"boundary
quality 是 F1 瓶颈"作为 v2 的改进目标。

### `traditional_signals_v2/`
在 v1 基础上加 frame_match 做 Layer 1.5 边界 refine。**F1@IoU≥0.7 = 0.53**
（+0.17）。六次尝试才找对集成点（voting / additive boost / max-contrast 都失败，
最终是 max-IoU ∩ v1 span + 双重 guard rails），全过程见 `ITERATION.md`。

### `frame_match_probe/`
探索"插入广告的起止必然是 frame-exact splice"这个结构假设。**假设成立**（30/30 GT
广告的前后帧 cos ≥ 0.90）。但作为独立检测器 F1 天花板 0.35（节目里也有"静态镜头 →
动态内容 → 静态镜头"的结构）。**作为边界 refiner 价值极高**（sub-second 精度），
这是 traditional_signals_v2 的基础。

### `fullvideo_vlm_spike/`
测试"整视频直接扔 Qwen3-VL 当广告检测器"的 baseline。5 次迭代（采样率、chunk
大小、shot 对齐、prompt 调优），**天花板 F1 ≈ 0.23**（P=1.0, R=0.13）。核心教训：
- VLM 的 grounding 能力比想象弱，prompt 压不住 FP
- 稀疏大窗口 > 密集小窗口（反直觉但稳定）
- VLM 作为主检测器行不通 → 需要"Stage 1 找 + Stage 2 判决"两阶段架构
- 这直接导向了 analyzer_v2 的设计

---

## 数据与复现

### 依赖

- Python 3.11+，`.venv/`（本地，未入 git）
- MLX + `mlx-vlm` + `mlx-whisper`（Apple Silicon，本地推理 Qwen3-VL-8B 6bit）
- `openai/clip-vit-base-patch32` 透明下载
- `PySceneDetect`, `librosa`, `opencv-python`

### 运行 analyzer_v2（9 视频全量）

```bash
cd Project
for i in 001 002 003 004 005 006 007 008 009; do
  .venv/bin/python -m analyzer_v2.main --video test_$i --run-name t$i
done
```

每视频输出到 `analyzer_v2/output/t<id>/`：
- `segments.json` — 最终分段（v1 schema）
- `localized.json` — 广告预测列表
- `verdicts.json` — Stage 2 每候选的 VLM 原话
- `eval.json` — IoU 评估报告

### 目标指标

**F1 @ IoU ≥ 0.7**（硬标准；IoU≥0.3 容易被"预测段够宽蒙对 GT"污染 —— v1 就吃过这
个亏）。

---

## 协作 & 规范

- 代码：遵循每个模块的 README 里"architecture" 段 —— 动主 pipeline 前先看
- 实验：新想法先开 `experiments/<name>/` 独立跑一遍 + 写 README 归档，再决定要不要
  合进 `analyzer_*`
- 记录：重大架构决定写进对应 module 的 `ITERATION_LOG.md`（见 analyzer_v2 的例子）

---

## 许可 & 版权

- 源视频（`Project Material/videos_with_ads/`）可能包含第三方广告素材，已 gitignore
- GT 标注 json 由本项目自制 / 教师提供
- 代码：遵循 USC 学术诚信政策；非合作组员请仅作阅读参考

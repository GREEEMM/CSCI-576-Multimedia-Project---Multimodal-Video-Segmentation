# CSCI-576 Multimedia Project — 多模态视频分段

USC CSCI-576 Spring 2026 课程项目。目标：**在长视频里自动定位插入的广告段，返回
精确的起止时间**，下游用于广告跳过 / 片段抽取。

数据集：教师给的 5 条视频 + 我们自己用 `dataset_builder/` 合成的 4 条，共
**9 条测试视频 / 30 个 GT 广告**。每条视频 ~20-30 分钟。

---

## 当前状态（2026-04-21）

- **analyzer_v2 已冻结**，F1 @ IoU ≥ 0.7 = **0.781**（9 视频冷跑 20.9 分钟）
- **analyzer_v3 在早期 probe 阶段**，正在决定架构方向
- 已完成两个 v3 相关诊断：
  1. v2.2 信号自信度诊断（已归档到 `analyzer_v2/ITERATION_LOG.md` Day 4）
  2. shot-CLIP 边界选择 probe（`analyzer_v3/probe_shot_clip.py`）—— **负结果**，CLIP margin 无法从 shot 切点枚举中挑出真实边界
- **下一步未定**：在 VLM shot-选择方案、shot-aligned fusion 改造、或 v2.1 封版之间抉择

---

## 目录结构

```
Multimedia Project/
├── Project/
│   ├── analyzer_v1/              第一版：品牌词表 + VLM 全视频扫描
│   ├── analyzer_v2/              当前冻结版：7 信号 + FM refine + VLM 判决
│   ├── analyzer_v3/              新架构探索（进行中）
│   ├── experiments/              支撑性实验（每个都有自己的 README）
│   │   ├── traditional_signals_v1/
│   │   ├── traditional_signals_v2/
│   │   ├── frame_match_probe/
│   │   └── fullvideo_vlm_spike/
│   └── dataset_builder/          合成带广告的测试视频的工具
└── Project Material/             教师给的源素材
    ├── Project_Spring2026.pdf    课程规格
    ├── video_info/               GT 标注 json（9 条视频）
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

## analyzer_v3 —— 探索中（未出架构）

起点是一个尖锐的问题：**v2.1 的 IoU 靠 FM refine 硬撬，fusion 本身给出的候选
边界就 ±20-30s，能不能换一个更本质的架构**？

### 目前做了两个 probe（均在 v2 ITERATION_LOG 记录 + v3 目录留档）

**Probe 1（信号自信度 diagnose）**：发现 FM refine 在对比度低（z < 0）的 event
上会**系统性失败**，t003 的 GT1/GT2 都是这样崩的。结果归档后删除（artifact 临时）。

**Probe 2（shot-CLIP 边界选择）**：验证"用 PySceneDetect shot 切点枚举所有
(start, end) 组合，用 CLIP margin 选最高分"这个思路。**结果为负**：
- 真实边界**确实在枚举里**（best IoU 0.95+ 全部可达）
- 但 CLIP margin **总是偏好短子窗口**（广告内部 5-15s 的高光片段）
- 长广告（t008 142s）甚至全段 margin 为负，CLIP 认为整段"不够像广告"

详见 `analyzer_v3/probe_shot_clip.py` + `probe_shot_clip_out/results.json`。

### 接下来的候选方向

还没定。三选一（跟导师/合作者讨论中）：
1. **VLM 做 shot 二选一**：把问题离散化成"从 10-60 个 shot 切点里选 start 和 end"
2. **Shot-aligned fusion**：Stage 1 直接输出 shot 对齐的段
3. **承认 IoU≥0.9 不可达，冻结 v2.1**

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

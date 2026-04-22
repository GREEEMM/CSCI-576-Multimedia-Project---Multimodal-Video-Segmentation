# fullvideo_vlm_spike

整视频一次性扔给 VLM，找广告段 `[start_sec, end_sec]`。作为后续更精细方案的 baseline（floor）。

## 运行

```bash
# 用 Project/.venv 里的 python
../../.venv/bin/python spike.py \
  --video "../../../Project Material/videos_with_ads/test_001.mp4" \
  --gt    "../../../Project Material/video_info/test_001.json" \
  --out   out_test_001.json
```

单视频（~25 min）端到端 ~17s（6bit MLX）。

## 程序结构（`spike.py`）

```
main()
 ├─ ffprobe                    取视频时长
 ├─ detect_shot_boundaries()   PySceneDetect 扫 shot 硬切点（缓存到 shots_cache/）
 ├─ plan_shot_chunks() /       滑动窗口，window 端点吸附到最近的 shot 边界
 │  plan_chunks()              （--no-use-shots 时回退到纯数学切分）
 ├─ load(model)                mlx_vlm 加载 Qwen3-VL
 └─ for each chunk:
     ├─ extract_frames()       ffmpeg 按 sample_every 均匀抽帧
     ├─ run_vlm()              拼 [t=..s] + image 交错 → generate()
     └─ _parse_json()          剥 code fence / 正则抽 {...}
 ├─ merge_ads()                合并重叠 / 相邻预测（gap_tol 秒内）
 └─ evaluate()                 贪心 IoU@0.5 匹配 GT → P/R/F1
```

### chunk 划分策略（v5 起）

| 步骤 | 做什么 | 作用 |
|---|---|---|
| 1. shot 检测 | PySceneDetect ContentDetector 扫整视频得 ~90 个 boundary | 广告起止 ⊆ shot 切点，shot 是广告边界的**超集** |
| 2. 滑窗规划 | stride = `chunk_len - overlap`，目标端点 `[0, 600, 450, 1050, …]` | 覆盖整视频、保留 overlap 冗余 |
| 3. 端点 snap | 每个 window 的 start/end **吸附到最近 shot 边界** | 降低"把广告拦腰切"的概率 |
| 4. 内部采样 | 每个 chunk 内仍用 `ffmpeg fps=1/sample_every` 均匀抽帧 | shot 信息不用于采样，只用于切分 |

**为什么需要 overlap**：shot 对齐不是 100% 保险——如果一个广告内部的某个 shot 切点靠近 chunk 目标末端，还是会在广告内部切。overlap=150s 是第二层保险，让边界处的广告被相邻 chunk 看到两次，后处理 merge 消重。

**shot 缓存**：`shots_cache/{video_stem}.shots.json`，下次同视频跳过检测（单次 ~8s/25min 视频）。

### 关键函数

| 函数 | 职责 |
|---|---|
| `detect_shot_boundaries(video, duration, cache_path)` | 调 PySceneDetect，返回排好序的边界时间戳（含 0 和 duration），缓存到 json |
| `plan_shot_chunks(boundaries, chunk_len, overlap)` | 滑窗，端点 `snap` 到最近 shot 边界 |
| `plan_chunks(duration, chunk_len, overlap)` | fallback：纯数学滑窗（`--no-use-shots`） |
| `extract_frames(video, start, end, sample_every, ...)` | ffmpeg 抽帧，时间戳 = `start + i·sample_every + sample_every/2`（窗口中点） |
| `run_vlm(model, processor, frames, max_tokens, context="")` | 单次 VLM 调用，交错 `[t=..s]` 文本 + 图像 |
| `_parse_json(s)` | 容错 JSON 解析：剥 ```code fence``` → `json.loads` → 失败退回正则匹配 `{...}` |
| `merge_ads(ads, gap_tol)` | 按 `start_sec` 排序，若下一段 `start ≤ 上一段 end + gap_tol` 则 union；过滤零长度；品牌取并集 |
| `evaluate(pred, gt_path)` | IoU 贪心匹配，IoU≥0.5 记 TP |

## 参数与默认值

| 参数 | 默认 | 说明 |
|---|---|---|
| `--model` | `lmstudio-community/Qwen3-VL-8B-Instruct-MLX-6bit` | VLM |
| `--sample-every` | `10.0` | 每 N 秒抽一帧 |
| `--chunk-len` | `600.0` | 每个窗口长度（秒） |
| `--overlap` | `150.0` | 相邻窗口的重叠长度（秒） |
| `--merge-gap` | `15.0` | 跨 chunk 预测合并的相邻容差（秒） |
| `--use-shots` / `--no-use-shots` | `True` | 是否把 chunk 端点吸附到 shot 边界（PySceneDetect） |
| `--max-pixels` | `360*360` | 每帧缩放上限 |
| `--max-tokens` | `2048` | 每次生成上限 |
| `--context` | `""` | 可选节目描述，塞进 user header |

## 输入/输出

- **输入视频**：`.mp4`
- **GT 格式**：`{"inserted_ads": [{"final_video_ad_start_seconds": ..., "final_video_ad_end_seconds": ...}, ...]}`
- **输出 JSON**：`{meta, chunk_results, raw_ads, ads, evaluation}`
  - `ads` 是 merge 后最终预测
  - `raw_ads` 是 merge 前每 chunk 直出（调试用）
  - `chunk_results[*].raw` 保留 VLM 原始文本（排查 JSON 解析失败）

## 迭代经验

| 版本 | 采样/切分 | Prompt 特征 | F1 (9 videos) | 备注 |
|---|---|---|---|---|
| v1 (4bit) | 10s / 3非重叠 | "usually 2–4 ads" / "scan every frame" | 0 | thinking 模型 max_tokens=1024 被截，没输出 JSON |
| v1 (6bit) | 同上 | 同上 | **0.176** | 能出 JSON 了，但 FP 爆炸（test_005 12 preds），也会越界幻觉时间戳 |
| v2 | **1s / 10非重叠** / chunk_len=146s | 严格 + 负例 + 时间戳白名单 | — (部分跑) | test_001 F1 从 0.667 跌到 0.40：长广告（118s iPhone）跨边界被切成半 |
| v2 + ctx | 同 v2 | + "This is a TED Talk" 节目描述 | 0 | TED logo FP 反而扩大；context 让模型更保守，Lay's 从命中变漏报 |
| v3 | 10s / **600s 窗口 + 150s 重叠 + merge** | v2 的严格 prompt | **0.235** | **P=1.00 / R=0.133**：结构性改动方向对（零 FP），但 prompt 太保守 |
| v4 | 同 v3 | 加回 "a few (2–5) ad breaks" + "single-frame ads still count" | 0.182 | P=1.0 / R=0.100；个别视频此消彼长（test_005 新中，test_004/007 变漏），净 −1 TP |
| v5 | **shot-boundary chunking** + 10s 采样 / 600s 窗口 / 150s overlap（shot 对齐） | 同 v4 | 仅 test_001: 0.4 | iPhone IoU=0.92 保持；Lay's 被识别但预测窗口太窄（IoU=0.06）；"On Average" 漏，附近出现 TED FP。未跑完 9 视频，**告一段落** |

### 关键教训（按重要性）

1. **Prompt 加节目描述（"This is a TED Talk, TED logo is not an ad"）没用。** 模型不听，TED 还是被标成 FP。结论：VLM 的 grounding 能力比想象弱，不能靠 prompt 工程压 FP。
2. **稀疏大窗口 > 密集小窗口**（至少在这个模型上）。10s 采样 / 600s 窗口 → iPhone 广告 IoU=0.92。1s 采样 / 146s 窗口 → 同一个广告 IoU=0.14（被切断）。推测：大窗口让模型看到广告 vs 节目的"色块对比"，更容易形成连续段判断。
3. **chunk 重叠 + merge 是零成本的刚需。** 无重叠时长广告必被拦腰切；重叠 + `gap_tol=15s` 的 union 几乎不引入新 FP（v3 是 P=1.0 的主要贡献因素）。
4. **Qwen3-VL-8B 的 thinking 模式会吃光 max_tokens。** 4bit 版全部 3 个 chunk 都在自言自语里被截，一个 ad 也没输出。6bit lmstudio 版本表现正常（可能模板不一样，未 verify）。
5. **"do NOT invent ads" + "usually 2–4" 都别直接写进 prompt。** 前者让 recall 崩（v3），后者诱导硬凑 FP（v1）。中性表述最稳（"a few, often 2–5"）。
6. **评估里 `end_sec > start_sec` 的守门**很关键。模型偶尔输出 `[1445, 1445]` 这种零长度段，merge_ads 里直接过滤就 P 拉满。
7. **把时间戳约束在输入的白名单里**（prompt 说 "Both timestamps MUST appear in the [t=..s] tags above"）能减少越界幻觉（v1 曾预测 1577s，而视频只有 1458s），但不是 100% 有效——还是建议加后处理 clamp。
8. **Prompt 工程的 ceiling 很低。** v3 → v4 微调措辞，个别视频此消彼长，F1 几乎无变化（0.235 → 0.182，差的 1 个 TP 纯粹是 IoU≈0.5 处的随机漂移）。靠改 prompt 从 R=0.13 冲到 R=0.5+ 基本不可能，需要结构性方案（两阶段 / shot boundary / 换模型）。
9. **shot-boundary chunking 单独做，收益有限。** v5 在 test_001 上 F1=0.4（vs v4 的 0.5）。shot 对齐**没解决**根本问题——模型对广告起止的识别精度本来就有限，把 chunk 边界切得再准，模型仍然会把 Lay's 广告只报成 10s 窗口、仍然会漏 "On Average"、仍然在它附近凭空报 TED。shot boundary 的真正价值可能要配合"两阶段 localize"才能体现：让 stage-2 的候选窗口 start/end 吸附到 shot 边界上。单独使用时，只有 iPhone 这类"长广告 + 原本跨 chunk"的情况能受益。

### 尚未解决

- **长广告（120s+）IoU 不稳**：窗口重叠缓解了边界切，但模型对"一个广告中间突然夹了品牌过渡"的鲁棒性仍差。
- **短广告（~10s）大概率漏**：sample_every=10s 时一个 10s 广告只落 1 帧，容易被当成噪声。
- **没有 program-type 先验**：test_005/007 之类节奏快的节目，模型把所有高动态场景都当广告。节目描述 prompt 无效（见教训 1），需要结构化方案：两阶段 scout→verify、或 shot-boundary chunking。

## 下一步候选

1. **两阶段**：stage 1 稀疏粗扫给候选 + 节目类型；stage 2 窗口中心对准候选做精修（shot boundary 可以在 stage 2 用来吸附 start/end）——这是当前看起来最有希望的方向
2. 换更强的模型（Qwen3-VL-32B / GPT-4o）看识别 ceiling——目前的瓶颈明显是 VLM 本身对"广告 vs 节目"的判别能力，不是 pipeline
3. 把 shot 边界**显式标进 prompt**（例如 `[t=106.61s] ← cut`），让模型借助结构信息判断"这里画面突变"，可能帮助精定位 start/end

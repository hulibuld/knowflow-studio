# 首个 3 分钟科普视频示例（`examples/first_3min_video`）

**主题**：《全球气候观测 175 年：从地面气象站到卫星遥感》  
**结构**：6 章（`ch01`–`ch06`）、18 个 Beats，完整覆盖 5 类核心视觉原语（`editorial_card`、`timeline_cycle`、`data_chart`、`split_compare`、`evidence_doc`）。

## 实测输出指标（`qa_report.json` 与 `06_export_manifest.json`）

- **总时长**：`180.0s`（3 分 00 秒；6 × 30.0s 章节）
- **视频流**：`960x540`，`yuv420p`，CFR `30.00 fps`，`+faststart`（`final.mp4`，约 4.5 MB）
- **音频流**：`48000 Hz` 立体声，两遍 `loudnorm` 处理后 `I = -16.00 LUFS`、`TP = -7.93 dBTP`（`linear`）
- **字幕文件**：SmartSub 外挂字幕 `captions.ass` 与 `captions.srt`
- **6 项母带 QA 门禁**：`qa_passed = true`
  - QA#1（`av_sync_and_encoding`）：`PASS` — 音画同步偏差 `0.0ms`，`yuv420p`，CFR `30.00fps`，`+faststart`
  - QA#2（`master_loudness_and_peak`）：`PASS` — `I=-16.00 LUFS`，`TP=-7.93 dBTP`（`linear`）
  - QA#3（`black_frame_and_silence`）：`PASS` — 零异常黑屏（`>200ms`）且零异常静音空洞（`>1.5s`）
  - QA#4（`layout_overflow_and_collision`）：`PASS` — 18 个 beats 共 74 个 `check_frames` 全部通过，无溢出、碰撞或缺字
  - QA#5（`whitelist_aware_freeze`）：`WARN` — 离线 `stub_dev` 静态帧存在 1 段预期内的非白名单静止区间（`>2.5s`）
  - QA#6（`dual_disclosure_and_license`）：`PASS` — 双重 AI 声明（画面角标 + MP4 元数据）与素材版权门禁通过

## 透明性说明与生产环境重跑命令

本目录中随仓库提供的可复现示例完全离线构建，使用确定性开发后端（`offline_synth_dev` 48 kHz 音频、`synthetic_dev` 对齐器、`stub_dev` 渲染器 `scale=0.5`、`--no-hardsub`），以便在无需付费 API 密钥或无头 Chromium 的环境下直接验证。如需使用真实 Fish Audio 配音、Qwen3-ForcedAligner 对齐以及 Playwright-CDP 1080p 渲染 + 硬字幕压制生产版本，可执行：

```bash
knowflow run --job-dir examples/first_3min_video --prod \
  --voice-provider fish_audio --aligner-provider qwen3_aligner \
  --render-stack playwright-cdp --scale 1.0
```

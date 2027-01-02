# KnowFlow Studio

**中文** | [English](README.en.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/hulibuld/knowflow-studio/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

**KnowFlow Studio** 是一套**本地优先（Local-First）**、源码可编辑的 AI 泛科普视频自动化工作流（MIT 协议）。它把"文档 → 文案编译 → 分镜编译 → 分章配音 → 强制对齐字幕 → 确定性视觉渲染 → 母带混音与 6 项 QA 门禁"拆解为可审计、可局部重拍（`retake`）的工程流水线，并提供平台无关的对标拆解（`knowflow ref`）与跨平台 Agent Skill（`skills/knowflow/`）。

## 快速上手（4 步实跑）

核心包零 PyTorch、零无头浏览器依赖，60 秒内即可安装完成并零 API 密钥跑通离线 Demo：

```bash
# 1. 安装核心依赖（推荐使用 uv + 锁文件；开发环境可加 --extra dev，也可用 pip install -e ".[dev]"）
uv sync --frozen

# 2. 准备离线 CC0 基础音频包（预览计划可先加 --dry-run）
uv run knowflow setup --skip-render --skip-fonts

# 3. 检查宿主机 FFmpeg（libass / loudnorm / 1s 冒烟编码）与缓存状态（跳过字体时退出码为 1 属正常，离线 Demo 可直接继续）
uv run knowflow doctor

# 4. 零 API 密钥体验离线 Demo（回放 S2–S4 静态素材，实跑 S5 对齐 + S6 渲染与 6 项 QA）
uv run knowflow run --demo --job-dir ./jobs/demo_out
```

> **平台与 Python 版本说明**：Windows PowerShell / `cmd.exe` 可直接运行 `uv sync --frozen` 与 `uv run knowflow ...`（或先激活 `.venv\Scripts\activate` 后直接执行 `knowflow ...`）。核心包支持 Python `>=3.10`（含 3.15）；如需安装本地语音可选包（`--extra asr` / `--extra aligner`，依赖 `qwen-asr==0.0.6` 与 `nagisa==0.2.11`），建议使用 Python `3.11–3.14`（如 `uv sync --python 3.12 --extra asr`）。如果宿主机 FFmpeg 未编入 `libass`，Demo 会自动回退为外挂字幕（`--no-hardsub`）并正常导出 `final.mp4` + `captions.ass` / `captions.srt`。

### 常用工作流命令

```bash
# 一键启动本地可视化四步创作台（零构建、无需 npm，浏览器打开 http://127.0.0.1:8765）
knowflow ui

# 运行完整流水线（开发模式）
knowflow run --job-dir ./jobs/my_project

# 修改文案或分镜后，仅重拍指定章节（双哈希自动跳过未变更步骤）
knowflow retake --job-dir ./jobs/my_project --chapter ch02

# 平台无关对标拆解：导入本地目录 → 提炼账号节奏 → 注入 --style-profile
knowflow ref import-manifest ./local_refs --manifest ./refs/import_manifest.json
knowflow ref analyze-account ./local_refs --output-dir ./refs/style_profile
knowflow run --job-dir ./jobs/my_project --style-profile ./refs/style_profile

# 通过薄壳 Agent Skill 进行 JSON-in / JSON-out 调用（macOS / Linux / Windows 通用）
python skills/knowflow/scripts/run_json.py --request '{"action":"run","args":{"demo":true,"job_dir":"./jobs/skill_demo"}}'
```

## 本地可视化创作台（`knowflow ui`）

执行 `knowflow ui` 即可在 `http://127.0.0.1:8765` 启动纯标准库、仅限本机回环访问的创作台（内置零构建完整前端，**无需安装 Node.js / npm**；如需二次开发前端，也可在 `frontend/` 中执行 `npm install && npm run build`，服务端将自动优先加载 `frontend/dist/`）：

1. **① 拖入参考素材**：支持新建项目与拖拽上传本地视频、图片、文档至 `jobs/<job_id>/assets/`，实时缩略图预览与管理。
2. **② 写口播稿与分镜**：在线编辑 `02_script.md`（实时统计字数与预计时长）和 `03_storyboard.yaml`（支持卡片预览 / YAML 源码切换），一键保存并触发全片生成。
3. **③ 预览成片与局部重做**：内置 HTTP 206 Range 拖拽播放、6 项大白话质检卡片与单章 `retake` 局部重做；离线 `--demo` 模式已升级为 Pillow + FFmpeg 动态知识卡片渲染器（告别纯白占位帧）。
4. **④ 已生成的素材库**：按成片视频、字幕、脚本/分镜、章节配音、参考素材自动分类，支持一键在线预览与下载。

## 3 分钟科普成片展示

仓库内置首个 3 分钟可复现科普示例工程：**[《全球气候观测 175 年：从地面气象站到卫星遥感》](examples/first_3min_video/README.md)**（[`examples/first_3min_video/final.mp4`](examples/first_3min_video/final.mp4)）。

- **结构与原语**：6 章（`ch01`–`ch06`）、18 个 Beats，完整覆盖 5 类核心视觉原语（`editorial_card`、`timeline_cycle`、`data_chart`、`split_compare`、`evidence_doc`）。
- **实测输出指标**（来自 `examples/first_3min_video/qa_report.json` 与 `06_export_manifest.json`）：
  - **总时长与封装**：`180.0s`（6 × `30.0s`），`960x540`，`yuv420p`，CFR `30.00 fps`，`+faststart`（约 `4.5 MB`）。
  - **母带响度**：`48000 Hz` 立体声，两遍 `loudnorm` 处理后 `I = -16.00 LUFS`、`TP = -7.93 dBTP`（`linear`）。
  - **6 项母带 QA 门禁**：`qa_passed = true`（音画同步 `0.0ms`、零异常黑屏/静音、18 Beats 共 74 个 `check_frames` 零溢出零碰撞、双标识 AI 声明与版权门禁全部 `PASS`；离线 `stub_dev` 静态帧触发 1 项预期内 `QA#5 WARN`）。
- **透明性声明**：该随仓示例使用确定性离线开发后端（`offline_synth_dev` + `synthetic_dev` + `stub_dev`，`scale=0.5`、`--no-hardsub`）构建，便于无密钥直接验证；如需接入真实 Fish Audio、Qwen3-ForcedAligner 与 Playwright-CDP 1080p 渲染生产成片，见 [`examples/first_3min_video/README.md`](examples/first_3min_video/README.md) 中的 `--prod` 命令。

## 3 学科公开语料 Benchmark

完整可复现脚本见 [`benchmarks/harness.py`](benchmarks/harness.py)，已落盘报告见 [`examples/demo_runs/benchmark_v1/benchmark_report.md`](examples/demo_runs/benchmark_v1/benchmark_report.md)。固定 3 篇公开语料覆盖**经济数据**（`01_economics_data`）、**历史时间线**（`02_history_timeline`）与**社科文献**（`03_social_science_lit`），对比 **KnowFlow（含 `--style-profile`）** 与 **Naive Baseline**：

| 指标 | KnowFlow (`--style-profile`) | Naive Baseline | 差值 (Delta) |
| --- | ---: | ---: | ---: |
| 端到端编译门禁通过率 | **100.0%** | 0.0% | +100.0 pp |
| 短 Beat 违规数 (`< 3.5s`) | **0** | 3 | -3 |
| 布局多样性门禁通过率 | **100.0%** | 0.0% | +100.0 pp |
| 数值 / 史实保真率 | **100.0%** (14/14) | 0.0% (0/14) | +100.0 pp |
| `data_chart` 数据溯源通过率 | **100.0%** (2/2) | 0.0% (0/2) | +100.0 pp |
| 3-gram Containment 去重通过率 (`<= 60%`) | **100.0%** | 0.0% | +100.0 pp |
| 平均非豁免 3-gram Containment（越低越好） | **4.8%** | 95.4% | -90.6 pp |
| 结构化人工 Checklist 均分（1–5，单评审） | **4.60** | 1.93 | +2.67 |

> **方法学与局限说明**：
> 1. **离线静态夹具定位（`benchmark_v1`）**：`benchmarks/cases/` 中的对照样本（含 Naive Baseline 的 0.0% 事实忠实度）为人工构造的确定性离线夹具，用于验证 Stage 2 / Stage 3 编译门禁与打分引擎的区分度与可复现性；若用于对外发布真实模型或系统优劣结论，需将静态夹具替换为真实成对 LLM 生成结果。
> 2. **单评审局限（Single-Rater）**：结构化 5 维度人工 Checklist 由单名评审（`rater_count=1`）打分，存在单一评审主观偏差，仅作定性参考，应与确定性工程/溯源/去重指标联合解读。

## 平台支持矩阵

| 模块 / 能力 | macOS (`arm64`) | macOS (`x86_64`) | Linux (`x86_64`) | Windows (`x86_64`) | 说明 |
| --- | :---: | :---: | :---: | :---: | --- |
| **Core CLI & 离线流水线** (`core`) | 官方支持 | 官方支持 | 官方支持 | Experimental | 跨平台 `filelock`；进程树清理 POSIX 走进程组、Windows 走 `taskkill /T /F` |
| **本地强制对齐** (`[aligner]` / `Qwen3-ForcedAligner`) | 官方支持 | 远程调用 | 官方支持 | 远程调用 | Intel Mac 与 Windows 可在 `knowflow run` 中通过 `--aligner-url` 连接远程强制对齐 HTTP 服务 |
| **语音转写** (`asr_backend`) | 默认可用 | 默认可用 | 默认可用 | 默认可用 | 默认 `openai_compat` `/audio/transcriptions`；可选 `[asr]` 本地 `Qwen3-ASR` |
| **Agent Skill 薄壳** (`skills/knowflow/`) | 官方支持 | 官方支持 | 官方支持 | 官方支持 | 纯标准库 JSON I/O，兼容 macOS `/tmp`/`/var` 系统软链与 Windows UTF-8 BOM / 控制台编码 |
| **生产渲染栈** (`[render-playwright]`) | Proposed | Proposed | Proposed | Experimental | 预设 Playwright+CDP，待实机 `S0-2` 压测后于 [ADR-001](docs/adr/001-render-stack.md) 最终锁定 |

## 开源合规与透明声明

- **MIT 主仓零爬虫隔离**：本仓库仅提供平台无关、内容中立的本地导入清单协议 [`Local Import Manifest`](docs/local_import_manifest.md)（`import_manifest.json`），**不包含任何平台爬虫、登录态抓取或反风控编排代码**；所有参考音视频与文稿均由用户在仓库之外自行合法准备后本地导入。
- **人声授权与 AI 双标识**：生产模式使用克隆/指定人声必须显式通过 `--confirm-voice-consent` 落盘结构化授权留痕；导出成片强制写入视觉 AI 角标与 MP4 容器元数据双标识（`QA#6` 门禁校验）。
- **成本硬熔断与隐私脱敏**：所有付费 LLM / ASR / VLM / TTS 调用均接入 `--max-cost-usd` 调用前与累计硬熔断；日志与错误输出经 `Scrubber` 自动脱敏 API Key、Token、Authorization Header 与本机用户名路径。
- **第三方素材许可**：缓存字体（`Noto Sans CJK SC` `Regular`/`Bold`，`OFL-1.1`）与基础音频包（`CC0-1.0`）清单及哈希校验说明见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

## 架构文档与测试

- **架构决策记录（ADR）**：
  - [ADR-001：渲染栈选型（Playwright+CDP vs Remotion）](docs/adr/001-render-stack.md)
  - [ADR-002：源码双哈希级联失效与跨平台 `filelock`](docs/adr/002-dual-hash-and-filelock.md)
  - [ADR-003：确定性 TN、多音字覆写与 Banded-LCS 回溯](docs/adr/003-tn-polyphone-and-lcs-alignment.md)
  - [ADR-004：AI 双标识声明与 MIT 导入隔离](docs/adr/004-ai-disclosure-and-mit-isolation.md)
- **扩展协议**：[`Local Import Manifest 规范`](docs/local_import_manifest.md) · [`Agent Skill 文档`](skills/knowflow/SKILL.md)
- **本地运行测试**：

```bash
# 运行全部单元测试（M0–M3）
python -m unittest discover -s tests -p "test_*.py"

# 复现 3 学科离线 Benchmark
python -m benchmarks.run_benchmark --output-dir ./jobs/bench_check --json
```

## 许可证

本项目基于 [MIT License](LICENSE) 开源。

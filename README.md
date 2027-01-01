# KnowFlow Studio

本地优先（Local-First）的 AI 泛科普视频自动化工作流（MIT 协议）。

## 当前进度

- **Spike 0（`S0-1`）**：已完成离线文本规范化（TN）、多音字标注、Banded-LCS 对齐与 SmartSub 字幕流水线及单元测试（`spikes/s0_1_tn_lcs/`）；`--live` 模式的 Fish Audio 与 Qwen3-ForcedAligner 联调待目标 API/GPU 环境实测。
- **Milestone 0（`M0-1` – `M0-4`）**：已完成核心脚手架、Pydantic v2 Schema、原子存储与 `list_jobs`、跨平台 `JobLock` 与 `ProcessTreeGuard`、`HardwareProbe v2`（`knowflow doctor`）、`knowflow setup`、命名脱敏器 `Scrubber`、预算熔断 `CostGuard`（`--max-cost-usd`）及兼容本地 Ollama 的 `OpenAICompatClient`。
- **Milestone 1（`M1-1` – `M1-7`）**：已完成端到端离线流水线与本地回归测试：
  - **Stage 2（文案编译）**：`02_script.md` 解析、双哈希变更追踪、多音字复核与预算守卫。
  - **Stage 3（分镜编译）**：`03_storyboard.yaml` 与 `DESIGN.default.md` 样式系统、保留注释的 `ruamel.yaml` 自动修复与素材版权门禁。
  - **Stage 4（配音与音频）**：按章检查点、人声授权校验、`loudnorm` 响度规范化与音频资产包校验。
  - **Stage 5（对齐与字幕）**：强制对齐、SmartSub 双端字幕（`captions.ass` / `captions.srt`）与累计帧量化时间轴编译。
  - **Stage 6a（视觉渲染）**：渲染核、5+1 核心视觉原语、布局溢出/碰撞检测与事务式自动修复。
  - **Stage 6b（母带混音与导出）**：分章呼吸尾 Room Tone、BGM 侧链闪避、跨平台硬字幕/MP4 混流与 6 项母带 QA 门禁（`--prod` 严格执行商业许可白名单与前置纯人声静音检测）。
  - **CLI 编排与示例**：统一 `knowflow run` / `knowflow retake`（双哈希级联失效与单章重拍）、离线 `--demo`（`fixtures/demo_science/`）以及首个 3 分钟科普示例工程（`examples/first_3min_video/`）。
- **ADR-001（`docs/adr/001-render-stack.md`）**：当前状态为 `Proposed`，待实机 `S0-2` 渲染栈压测后最终锁定。

> 说明：当前仓库内自动化测试（107 项）与示例视频基于确定性离线开发后端验证通过；生产模式（`--prod`）需接入真实的 Fish Audio / Qwen3-ForcedAligner 与 Playwright-CDP 渲染环境。

## 快速上手

```bash
# 轻量化核心安装（不依赖 Torch 或 Chromium）
pip install -e ".[dev]"

# 检查本机 FFmpeg（libass + loudnorm + 1 秒冒烟编码）与缓存状态
knowflow doctor

# 预览缓存资产准备计划
knowflow setup --dry-run

# 准备离线 CC0 基础音频包（粉噪 Room Tone、氛围垫乐、轻提示音）
knowflow setup --skip-render --skip-fonts

# 零 API 密钥体验离线 Demo（回放 S2–S4 静态素材，实跑 S5/S6a/S6b）
knowflow run --demo --job-dir ./demo_out

# 运行完整流水线（开发模式）
knowflow run --job-dir ./my_project

# 修改文案或分镜后，仅重拍指定章节（双哈希自动跳过未变更步骤）
knowflow retake --job-dir ./my_project --chapter ch02
```

## 示例与测试

- **离线 Demo 素材**：`fixtures/demo_science/`（2 章 4 beats，含 SHA-256 完整性清单 `demo_manifest.json`）。
- **3 分钟科普示例工程**：见 [`examples/first_3min_video/README.md`](examples/first_3min_video/README.md)（6 章 × 30s = 180.0s，覆盖全部 5 类核心原语）。
- **运行单元测试**：

```bash
python -m unittest discover -s tests -q
```

## 许可证

本项目基于 [MIT License](LICENSE) 开源。内置或缓存的字体与音频素材许可说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)（`OFL-1.1`、`CC0-1.0`）。

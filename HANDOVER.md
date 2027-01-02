# KnowFlow Studio — 项目交接文档（HANDOVER）

> **更新日期**：2027-01-02  
> **仓库地址**：`https://github.com/hulibuld/knowflow-studio`（MIT License）  
> **本地工作目录**：`<repo-root>`  
> **基线提交**：`6651a45`（已完成 M0–M3 与 M4-0，全量通过独立对抗审计 `PASS (0 P0, 0 P1)`）

## 1. 项目总览与里程碑完成状态

KnowFlow Studio 是一套本地优先（Local-First）、源码可编辑的 AI 泛科普视频自动化流水线。截至当前基线，已完成 **M0 → M1 → M2 → M3 → M4-0** 的全部功能交付与零上下文独立对抗审计：

| 里程碑 | 核心交付内容 | 状态 |
| --- | --- | :---: |
| **M0 基础底座** | Schema 契约、原子存储、跨平台 `filelock`、进程树清理、敏感信息 `Scrubber`、成本硬熔断、4 篇架构 ADR | 已完成 |
| **M1 核心视频流水线** | Stage 2 文案编译（TN/多音字 `{{say:display\|spoken}}` / `{{pron:...}}`）、Stage 3 分镜编译（5+1 视觉原语与防幻觉门禁）、Stage 4 分章配音与授权留痕、Stage 5 强制对齐与 SmartSub 字幕、Stage 6a 渲染（Playwright+CDP + 离线可视化卡片渲染器）、Stage 6b 母带混音与 6 项 QA 门禁、单章双哈希 `retake`、`examples/first_3min_video/` | 已完成 |
| **M2 平台无关对标拆解** | `Local Import Manifest`（零爬虫 MIT 隔离）、多后端 ASR（`openai_compat` / 本地 `Qwen3-ASR`）、`analyze-account` / `analyze-video` / `analyze-visual`、`--style-profile` 注入、3 学科公开语料 Benchmark 评测体系 | 已完成 |
| **M3 Agent Skill、开源规范与本地创作台** | 跨平台薄壳 Agent Skill（`skills/knowflow/`）、中英双语 README、三平台 GitHub Actions CI、`knowflow ui` 纯标准库本地服务 + 零构建四步新手引导式创作台 + Pillow/FFmpeg 动态卡片渲染器 | 已完成 |
| **M4-0 依赖与锁文件修复（P0）** | 修正 `qwen-asr>=0.0.6,<1.0`；核心依赖补全 `pillow>=10.0,<14.0`；生成并提交跨平台 `uv.lock`（200 包，零个人路径）；CI 三平台全部启用 `uv sync --frozen`；统一 ADR-001/004 字幕路径为 `backend/assets/subtitle_style.json`；同步更新双语 README | 已完成 |

## 2. 本机环境现状（macOS arm64）

- **Python 与 `uv` 锁文件环境**：`.venv/`（Python 3.15），已通过 `uv sync --extra dev --frozen` 同步（`filelock 3.32.7`、`pillow 13.0.0`、`pydantic 2.14.4`、`pytest 8.4.2`、`ruff 0.17.8`、`edge-tts 7.4.3`），并注册 `.venv/bin/knowflow`。
- **可选依赖与 Python 版本边界**：
  - 核心包与 `--extra dev` 支持 Python `>=3.10`（含 3.15）。
  - 如需启用 `--prod` 浏览器逐帧渲染，执行 `uv sync --extra dev --extra render-playwright --frozen` 并在带代理终端运行一次 `.venv/bin/playwright install chromium`。
  - 如需启用本地语音可选包（`--extra asr` / `--extra aligner`），因 `qwen-asr==0.0.6` 锁死 `nagisa==0.2.11`（无 `cp315` wheel），请使用 Python `3.11–3.14`（推荐 `uv sync --python 3.12 --extra asr`）。
- **系统工具**：Homebrew `ffmpeg` / `ffprobe` 位于 `/opt/homebrew/bin`（`console_server.py` 子进程已自动注入 `/opt/homebrew/bin:/usr/local/bin`）。本机默认 `ffmpeg` 未编入 `libass`，`--demo` 会自动回退为外挂字幕（`captions.ass` / `captions.srt`）并正常导出 `final.mp4`。
- **演示成片**：`jobs/demo_science/final.mp4` 已使用 Pillow + FFmpeg 动态知识卡片渲染器生成（`qa_passed=true`，非白屏实测 `YMIN=30 / YAVG=49.7 / YMAX=237`）。

## 3. 日常使用与开发命令速查

### 一键同步与启动四步新手创作台
```zsh
cd "<repo-root>"
uv sync --extra dev --frozen
uv run knowflow ui
```
浏览器访问 `http://127.0.0.1:8765`：
- **① 拖入参考素材**：新建项目或直接拖拽视频/图片/文档到 `jobs/<job_id>/assets/`。
- **② 写口播稿与分镜**：在线修改 `02_script.md` 与 `03_storyboard.yaml`（支持卡片预览与源码切换），一键保存并生成视频。
- **③ 预览成片与重做**：居中播放成片、查看 6 项大白话体检项、按章节点击「只重做选中章节」。
- **④ 已生成的素材库**：分类查看并一键预览/下载所有成片、字幕、脚本、配音与参考素材。

### 运行测试与离线基准评测
```zsh
uv run python -m unittest discover -s tests -p "test_*.py"
uv run python -m benchmarks.run_benchmark --output-dir ./jobs/bench_check --json
```

### 如需编译 React/Vite 前端产物（可选）
`frontend/.npmrc`（`legacy-peer-deps=true`）和精确锁定的 `frontend/package.json` 已修复 `npm 11` 依赖冲突：
```zsh
cd "<repo-root>/frontend" && rm -rf node_modules && npm install --cache /tmp/kf_npm_cache --no-audit --no-fund && npm run build
```
编译完成后，`knowflow ui` 会自动优先托管 `frontend/dist/`；未编译时则自动使用内置零构建四步创作台 `backend/cli/console_fallback.html`。

## 4. 核心目录地图

- `pyproject.toml` & `uv.lock`：依赖声明与跨平台统一锁文件（CI 强制 `--frozen`）。
- `backend/cli/main.py`：统一 CLI 入口（`setup / assets / run / retake / ref / compile-script / compile-storyboard / voice / align / render / export / ui / doctor`）。
- `backend/cli/console_server.py` & `backend/cli/console_fallback.html`：纯标准库单端口本地创作台服务端（回环绑定、严格 Origin CSRF 防护、跨平台软链/穿越拦截、单任务互斥锁）与零构建四步新手前端。
- `backend/render/engine.py`：Playwright+CDP 生产渲染器与 Pillow+FFmpeg 离线动态卡片渲染器（无 Pillow 时回退 FFmpeg `drawbox`）。
- `backend/assets/subtitle_style.json`：统一字幕安全区与右上角 AI 角标单一真相源。
- `skills/knowflow/`：薄壳 JSON-in / JSON-out Agent Skill（`SKILL.md` + `scripts/run_json.py`）。
- `docs/adr/`：4 篇核心架构决策记录（ADR-001 ~ ADR-004）。
- `examples/first_3min_video/`：内置 3 分钟 6 章 18 Beats 只读科普示例工程。
- `tests/`：M0–M3 完整回归与安全对抗测试集。

## 5. 经独立架构审核的 M4 后续路线图

以下路线图已通过独立架构审查，包含已识别的 P0/P1 避坑约束，后续开发可直接按序推进：

1. **M4-1a（真机语音联调与 MLX 兼容核验）**
   - 在 Python 3.12 环境实测 `qwen-asr==0.0.6` 真实 Python API（核验现有 `backend/providers/asr/transcribe.py` 的 `qwen_asr.load_model` 调用签名），实装 Qwen3-ASR + ForcedAligner + CPU VAD。
   - 若要引入 Apple Silicon `asr-mlx`（`mlx-audio>=0.6,<1.0`），必须先实测 `backend/core/lock.py` 对 `filelock>=4.3.0` 的兼容性，并在 `pyproject.toml` 同时添加 `python_version >= '3.11'` 环境标记与 `[tool.uv] conflicts`（`mlx-audio` 要求 `transformers>=5.14.0`，与 `qwen-asr==0.0.6` 的 `transformers==4.57.6` 互斥）。
2. **M4-1b（内容哈希配音缓存与错读自动发现）**
   - **严禁新增 `{shown|spoken}` 双轨语法**：直接复用仓库已实现的 ADR-003 `{{say:display|spoken}}` 与 `{{pron:...}}` 契约，避免破坏 Stage 2 Auto-Repair 标签保护。
   - 落地分句内容哈希 TTS 缓存（改单句只重算该句）、分步续跑，以及基于期望 `spoken` 文本与对齐/回转写对比的错读/漏字自动检测。
3. **M4-1c（实时字幕安全区预览与硬字幕实测）**
   - 由后端直接暴露 `SubtitleStyleConfig` 计算后的安全区与 AI 角标像素坐标，供 `knowflow ui` Step 3 实时叠加预览（避免前端重复计算）。
   - 在支持 `libass` 的 FFmpeg 环境下验证 `--hardsub` 硬字幕烧录与响度门禁真机链路。
4. **M4-2（视觉表现力与 ADR-001 最终锁型）**
   - 扩充 6 套视觉主题、本地离线 Lucide SVG 图标、确定性帧号驱动镜头焦点；引入 `check`（布局/对比度/溢出检查）、`snapshot --at`（单帧/接触表验收）与 `render --quality draft|prod`。
   - 先设定 `S0-2` 量化通过门槛（单帧耗时、峰值 RSS、CI 可复现性），再实测对比 `Playwright+CDP` vs `HyperFrames`（Apache-2.0），锁定单一引擎并将 ADR-001 更新为 `Accepted`。
5. **M4-3（真实语料 Benchmark v2 与成片自检）**
   - 将静态夹具评测升级为真实素材语料 `benchmark_v2`，并补齐成片后置自检（`ffprobe` + 抽帧接触表 + 音频分析 + 承诺项核验）。

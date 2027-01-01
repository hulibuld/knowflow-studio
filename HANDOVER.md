# KnowFlow Studio — 项目交接文档（HANDOVER）

> **更新日期**：2027-01-02  
> **仓库地址**：`https://github.com/hulibuld/knowflow-studio`（MIT License）  
> **本地工作目录**：`<repo-root>`  
> **基线提交**：`40f6cff`（已完成 M0–M3 全部里程碑与独立对抗审计）

## 1. 项目总览与里程碑完成状态

KnowFlow Studio 是一套本地优先（Local-First）、源码可编辑的 AI 泛科普视频自动化流水线。全项目已完成 **M0 → M1 → M2 → M3** 四个阶段的所有功能交付与零上下文独立对抗审计（均为 `PASS (0 P0, 0 P1)`）：

| 里程碑 | 核心交付内容 | 状态 |
| --- | --- | :---: |
| **M0 基础底座** | Schema 契约、原子存储、跨平台 `filelock`、进程树清理、敏感信息 `Scrubber`、成本硬熔断、4 篇架构 ADR | 已完成 |
| **M1 核心视频流水线** | Stage 2 文案编译（TN/多音字）、Stage 3 分镜编译（5+1 视觉原语与防幻觉门禁）、Stage 4 分章配音与授权留痕、Stage 5 强制对齐与 SmartSub 字幕、Stage 6a 渲染（Playwright+CDP + 离线可视化卡片渲染器）、Stage 6b 母带混音与 6 项 QA 门禁、单章双哈希 `retake`、`examples/first_3min_video/` | 已完成 |
| **M2 平台无关对标拆解** | `Local Import Manifest`（零爬虫 MIT 隔离）、多后端 ASR（`openai_compat` / 本地 `Qwen3-ASR`）、`analyze-account` / `analyze-video` / `analyze-visual`、`--style-profile` 注入、3 学科公开语料 Benchmark 评测体系 | 已完成 |
| **M3 Agent Skill、开源规范与本地创作台** | 跨平台薄壳 Agent Skill（`skills/knowflow/`，兼容 macOS 系统软链与 Windows UTF-8）、中英双语 README、三平台 GitHub Actions CI、`knowflow ui` 纯标准库本地服务 + 零构建四步新手引导式创作台 + Pillow/FFmpeg 动态卡片渲染器 | 已完成 |

## 2. 本机环境现状（macOS arm64）

- **Python 虚拟环境**：`.venv/`（Python 3.15），已安装核心依赖、`pillow 13.0.0`、`playwright 1.66.1`，并已通过可编辑安装注册 `.venv/bin/knowflow`。
- **系统工具**：Homebrew `ffmpeg` / `ffprobe` 位于 `/opt/homebrew/bin`（`console_server.py` 子进程已自动注入 `/opt/homebrew/bin:/usr/local/bin` 到 `PATH`）。注意本机 Homebrew `ffmpeg` 未编入 `libass`，因此 `--demo` 模式会自动回退为外挂字幕（`captions.ass` / `captions.srt`）并正常导出 `final.mp4`。
- **演示成片**：`jobs/demo_science/final.mp4` 已使用升级后的 Pillow + FFmpeg 动态知识卡片渲染器重新生成（`qa_passed=true`，非白屏实测 `YMIN=30 / YAVG=49.7 / YMAX=237`）。
- **Playwright Chromium（待按需下载）**：`playwright` Python 包已装好；如需开启 `--prod` 浏览器逐帧渲染，在带代理的本地终端执行一次：
  ```zsh
  .venv/bin/playwright install chromium
  ```

## 3. 日常使用与开发命令速查

### 启动四步新手本地创作台（推荐）
```zsh
cd "<repo-root>" && .venv/bin/knowflow ui
```
浏览器访问 `http://127.0.0.1:8765`：
- **① 拖入参考素材**：新建项目或直接拖拽视频/图片/文档到 `jobs/<job_id>/assets/`。
- **② 写口播稿与分镜**：在线修改 `02_script.md` 与 `03_storyboard.yaml`（支持卡片预览与源码切换），一键保存并生成视频。
- **③ 预览成片与重做**：居中播放成片、查看 6 项大白话体检项、按章节点击「只重做选中章节」。
- **④ 已生成的素材库**：分类查看并一键预览/下载所有成片、字幕、脚本、配音与参考素材。

### 运行单元测试与基准评测
```zsh
# 运行全部 M0–M3 单元测试（需在普通终端运行以允许绑定 127.0.0.1 测试端口）
.venv/bin/python -m unittest discover -s tests -p "test_*.py"

# 复现 3 学科离线 Benchmark
.venv/bin/python -m benchmarks.run_benchmark --output-dir ./jobs/bench_check --json
```

### 如需编译 React/Vite 前端产物（可选）
`frontend/.npmrc`（`legacy-peer-deps=true`）和精确锁定的 `frontend/package.json` 已修复 `npm 11` 的 `vite@undefined` 依赖冲突：
```zsh
cd "<repo-root>/frontend" && rm -rf node_modules && npm install --cache /tmp/kf_npm_cache --no-audit --no-fund && npm run build
```
编译完成后，`knowflow ui` 会自动优先托管 `frontend/dist/`；未编译时则自动使用内置零构建四步创作台 `backend/cli/console_fallback.html`。

## 4. 核心目录地图

- `backend/cli/main.py`：统一 CLI 入口（`setup / assets / run / retake / ref / compile-script / compile-storyboard / voice / align / render / export / ui / doctor`）。
- `backend/cli/console_server.py` & `backend/cli/console_fallback.html`：纯标准库单端口本地创作台服务端（仅限回环绑定、严格 Origin CSRF 防护、跨平台软链/穿越拦截、单任务互斥锁）与零构建四步新手前端。
- `backend/render/engine.py`：Playwright+CDP 生产渲染器与 Pillow+FFmpeg 离线动态卡片渲染器（无 Pillow 时回退 FFmpeg `drawbox` 动态卡片）。
- `skills/knowflow/`：薄壳 JSON-in / JSON-out Agent Skill（`SKILL.md` + `scripts/run_json.py`）。
- `docs/adr/`：4 篇核心架构决策记录（ADR-001 ~ ADR-004）。
- `examples/first_3min_video/`：内置 3 分钟 6 章 18 Beats 只读科普示例工程。
- `tests/`：M0–M3 完整回归与安全对抗测试集。

## 5. 已知局限与后续建议（M4 方向）

1. **生产级联调**：接入真实 API（LLM 文案/分镜生成、Fish Audio / OpenAI 兼容 TTS、Qwen3-ForcedAligner）并下载 Chromium 后执行 `--prod` 1080p 完整压测，完成 [ADR-001](docs/adr/001-render-stack.md) 最终锁型。
2. **React/Vite 前端同步**：目前最新四步新手引导式工作台已在零构建 `backend/cli/console_fallback.html` 完整落地；若后续需要模块化组件开发，可将四步工作流同步移植至 `frontend/src/App.tsx`。
3. **本机硬字幕支持**：如需在 macOS 本地烧录硬字幕（`--hardsub`），可安装带 `libass` 支持的 FFmpeg 构建（如 `homebrew-ffmpeg/ffmpeg/ffmpeg --with-libass`）。

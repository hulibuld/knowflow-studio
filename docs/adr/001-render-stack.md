# ADR-001: 渲染内核选型（Playwright+CDP vs Remotion）

- **状态**：Proposed（预设主栈 `Playwright+CDP`，最终锁定待 `S0-2` 目标渲染环境实测签字）
- **日期**：2026-12-31

## 背景
KnowFlow Studio 需要将 5+1 图文科普原语稳定渲染为 `1920x1080` CFR（30fps/24fps）视频，要求中文 `Noto Sans CJK SC` 零缺字、零容器溢出、与 `libass` 硬字幕共享底部安全区契约，且在单机环境下具备可控的渲染速度与内存占用。

## 决策
1. **预设主栈**：`Playwright + CDP`（硬件加速优先，无头浏览器按纯帧号 `frame / fps` 驱动逐帧截图 + 管道直喂 FFmpeg），以降低 Node/React 构建链维护成本并直接复用原生 DOM 布局测量（`await document.fonts.ready` + `check_frames` 溢出/碰撞检测）。
2. **唯一备选**：`Remotion`（仅当 `S0-2` 同场实测中 `Playwright+CDP` 未达标时切换，切换后立即锁定唯一栈，绝不维护双渲染引擎）。
3. **共享字幕契约**：无论胜出栈为何，均强制读取 `backend/assets/subtitle_style.json` 计算 1/2 行底部安全区与右上角 AI 角标碰撞盒。

## `S0-2` Go/No-Go 实测门槛（待在目标渲染节点执行）
- 样本：30s `1920x1080` 含 OFL 中文字体、多步 CSS 动效与 `data_chart` 图表。
- 通过标准：单帧渲染耗时、内存峰值可控、零缺字 `□`、零 VFR 抖动、输出满足 `yuv420p` + CFR + `faststart`。
- 实测结论将直接回填本文件并将状态更新为 `Accepted`。

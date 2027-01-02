# ADR-004: AI 双标识合规与 MIT 主仓导入隔离

- **状态**：Accepted
- **日期**：2026-12-31

## 背景
自动生成的泛科普视频需满足平台与监管对 AI 合成内容的显式/隐式标识要求；同时，开源 MIT 主仓必须与任何第三方平台的私有采集或反风控逻辑彻底隔离，避免合规与许可污染。

## 决策
1. **双层 AI 标识**：
   - **视觉显式层（M1-5a）**：由 `backend/assets/subtitle_style.json` 的 `ai_badge` 配置驱动，默认强制渲染右上角可见角标（`AI 辅助生成`）并将其坐标框纳入多点 `check_frames` 碰撞盒，上报 `ai_label_enabled: true`。
   - **封装隐式层（M1-6）**：在 `final.mp4` 容器元数据（`comment` / `encoder`）写入结构化 AI 生成声明，由 `ffprobe` 在 QA 环节自动校验。
2. **结构化声纹授权留痕**：自定义音色强制 `--confirm-voice-consent`，持久化 `{voice_id, speaker, confirmed_at, consent_version, proof_ref_sha256}`，并在日志与 `telemetry.json` 中经 `scrubber` 强制脱敏 `voice_id`。
3. **MIT 主仓与素材许可隔离**：
   - 对标分析模块（M2）仅消费中立本地清单 `import_manifest.json` 与本地目录，MIT 主仓内严禁包含任何平台爬虫、Cookie 抓取或反风控脚本。
   - 字体与 BGM/SFX 仅允许明确 OFL / CC0 许可资产入库，`unknown` 许可在 `--prod` 模式硬阻断导出。

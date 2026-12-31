# ADR-003: 确定性 TN、三层多音字与带状 LCS 声学回溯

- **状态**：Accepted（离线算法契约已通过；Fish Audio 内联音素标签 vs 同音字局部回退策略待 `S0-1 --live` 线上实测拍板）
- **日期**：2026-12-31

## 背景
中文泛科普稿高频出现历史年份、负百分比区间、英文模型名、科普单位与专名多音字。若将原始文本直接送入 TTS 或反向 regex 剥离标签做强制对齐，会产生误读、时间戳倒序跳变及跨节拍黑帧/帧漂移。

## 决策
1. **确定性 TN + `{{say:...}}` 覆写**：在 Stage 2 将数字、年份、时长语境、日期、分数、百分数与高频单位确定性展开为 `spoken`，明文禁止将原始 `display` 发往 TTS；保留 `{{say:原文|口播}}` 人工逃生舱并输出 TN 展开对照表。
2. **供应商无关多音字三层机制**：`{{pron:词|拼音}}` 行内覆写 > `lexicon/polyphones.yaml`（带区间重叠校验的 `exclude_contexts`）> `pypinyin` 审核提示。编译态仅存结构化 `pron_override`，由 Stage 4 Adapter 翻译。
3. **带状 LCS + LNDS + 两阶段离群点过滤 + 累积帧量化**：
   - 直接从 `spans[].spoken` 构造 `align_ref_text`（严禁从 `tts_text` 反向 strip）；英文/版本号按整词粒度对齐并合并 `<=220ms` 邻近子词。
   - 使用累积边界量化：`end_frame[i] = round(slot_end_ms * fps / 1000)`，`frame_count[i] = end_frame[i] - end_frame[i-1]`，彻底消除多节拍舍入漂移；呼吸尾显式拆分为 `breathing_tail_ms` / `breathing_tail_frames`。

## Spike 0 (`S0-1`) 验证记录
- **离线契约与对抗模糊测试（已验证）**：`spikes/s0_1_tn_lcs/test_s0_1.py` 16/16 通过；合成对齐报告 `lcs_match_ratio=0.994`、`span_nonempty_coverage=1.0`、`cumulative_frame_drift=0`（对比朴素逐段取整 `naive_frame_drift=-1`）、`breathing_tail_ms=400 / 12 frames`。
- **线上黑盒实测（待执行）**：`GATE_STATUS=OFFLINE_SYNTHETIC_ONLY_GATE_NOT_PASSED`，待配置 `FISH_API_KEY` 与真 `Qwen3-ForcedAligner` 节点运行 `--live` 并完成 WAV+SRT 人耳核验后锁定 `phoneme_tags` 或 `homophone_fallback`。

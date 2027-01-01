# Local Import Manifest (`import_manifest.json`) 规范

KnowFlow Studio 的对标拆解引擎（`knowflow ref`）**严格保持平台无关**，MIT 主仓内不包含任何平台爬虫、Cookie 提取或反风控逻辑。所有待分析素材均由用户自行准备在本地目录中，通过中立的 `import_manifest.json` 进行增量登记与断点追踪。

## 版权与合规声明

- KnowFlow Studio 仅读取用户本地提供的文稿、音频或视频文件。
- 用户对所有本地导入素材的版权、授权合法性，以及将其发送至外部 ASR / VLM API 的合规性自行承担全部责任。
- 如需私有采集脚本，请严格保留在本开源仓库之外。

## 支持的本地文件类型

| `kind` | 支持扩展名 | 用途 |
| --- | --- | --- |
| `transcript` | `.md`, `.txt`, `.srt`, `.vtt` | 直接参与 `knowflow ref analyze-account` 文风/钩子统计 |
| `audio` | `.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.aac` | 经 `asr_backend` 转写后参与结构与文风分析 |
| `video` | `.mp4`, `.mov`, `.mkv`, `.webm` | 抽音轨转写 + `analyze-visual` 视觉节奏分析 |

## `import_manifest.json` 字段结构（`schema_version: "1.0"`）

```json
{
  "schema_version": "1.0",
  "manifest_id": "ref_a1b2c3d4e5f6",
  "created_at": "2027-01-01T00:00:00Z",
  "updated_at": "2027-01-01T00:00:00Z",
  "user_rights_notice": "KnowFlow Studio processes only user-supplied local files...",
  "items": [
    {
      "item_id": "sample_talk_1a2b3c4d5e6f",
      "rel_path": "talks/sample_talk.md",
      "kind": "transcript",
      "title": "sample_talk",
      "sha256": "<64-char-hex>",
      "size_bytes": 4096,
      "duration_ms": null,
      "language": "zh",
      "status": "pending",
      "transcript_path": null,
      "analysis_path": null,
      "error_code": null,
      "error_message": null,
      "imported_at": "2027-01-01T00:00:00Z",
      "updated_at": "2027-01-01T00:00:00Z",
      "tags": []
    }
  ]
}
```

## 增量导入与断点语义

- **路径安全**：`rel_path`、`transcript_path`、`analysis_path` 必须为归一化 POSIX 相对路径（禁止绝对路径、`..` 与符号链接）。
- **内容未变更**：若 `rel_path`、`sha256`、`kind` 均一致，保留既有 `status`（`transcribed` / `analyzed` / `skipped`）与产出路径，实现断点续跑。
- **内容变更**：若 `sha256` 变化，自动将 `status` 重置为 `pending` 并清空过期错误与产出指针。
- **磁盘缺失**：默认保留记录并发出 `REF_ITEM_MISSING_ON_DISK` 告警；传入 `--prune-missing` 时清理。
- **并发锁**：所有写入受目录级 `.knowflow_ref.lock` 与原子写（`.tmp -> fsync -> os.replace`）保护。

## CLI 用法

```bash
# 扫描本地素材目录并生成/增量更新 import_manifest.json
knowflow ref import-manifest ./my_refs --json

# 查看清单断点进度统计
knowflow ref status ./my_refs/import_manifest.json --json
```

## `asr_backend` 配置说明

| 后端名称 | 触发方式 | 计费与约束 |
| --- | --- | --- |
| `openai_compat`（默认） | 设置 `KNOWFLOW_ASR_API_KEY`（或 `OPENAI_API_KEY`），可选 `KNOWFLOW_ASR_BASE_URL` / `KNOWFLOW_ASR_MODEL` | 调用 `<base_url>/audio/transcriptions`（`verbose_json`），纳入 `--max-cost-usd` 硬熔断与 SSRF 校验 |
| `qwen3_asr`（可选本地） | 在 GPU / Apple Silicon 节点安装 `pip install -e '.[asr]'`，设置 `KNOWFLOW_ASR_BACKEND=qwen3_asr` | 本地推理零 API 费用，核心包不强依赖 `torch` |

运行 `knowflow doctor` 可检查当前 `asr_backend` 就绪状态。

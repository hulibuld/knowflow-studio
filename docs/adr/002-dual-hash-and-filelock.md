# ADR-002: 文件系统 SSOT、源码双 Hash 与跨平台并发锁

- **状态**：Accepted
- **日期**：2026-12-31

## 背景
单人创作者在本地高频修改 `02_script.md` 与 `03_storyboard.yaml` 并执行局部 `retake`；若缺乏原子写、并发锁与音画分离缓存失效机制，极易出现半写 JSON 损坏、并发写竞争，或“改卡片排版却误重跑付费 TTS”的成本浪费。

## 决策
1. **Filesystem SSOT**：`jobs/<job_id>/` 为唯一真源，任务列表直扫 `jobs/*/job.json`，不引入外部数据库。
2. **统一原子写**：所有状态与编译产物落盘严格走 `.tmp.<pid>.<rand> -> flush -> os.fsync -> os.replace`（POSIX 下同步 fsync 父目录），失败时自动清理临时文件。
3. **跨平台 `filelock` 与进程树清理**：任务锁使用 `filelock`（底层 POSIX `fcntl.flock` / Windows `msvcrt.locking`，进程崩溃由内核自动释放）；子进程通过独立进程组启动，捕获 `SIGINT/SIGTERM` 后清理整棵进程树（Windows 走 `taskkill /T /F`）。
4. **章级双 Hash 隔离**：
   - `audio_hash`：仅依赖 TN 后 `spoken`、`pron_override`、音色与语速。
   - `visual_hash`：依赖分镜内容、主题与 `visual_rhythm`。
   - 仅修改分镜/样式不触发 Stage 4 TTS 重跑；手动 `retake` 默认关闭 Auto-Repair 自动写回（仅报错，需显式 `--auto-repair` 且自动保留 `.bak` 备份）。

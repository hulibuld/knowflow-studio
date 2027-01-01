import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiError,
  OFFLINE_PREVIEW_JOB,
  checkHealth,
  getJobDetail,
  getJobLogs,
  getJobs,
  getManifests,
  triggerRetake,
} from "./api";
import { t } from "./i18n";
import type { JobDetail, JobSummary, Lang, LogLine, ManifestSummary, TaskMeta } from "./types";

const STAGE_KEYS = ["s2_script", "s3_storyboard", "s4_voice", "s5_align", "s6_export"] as const;

function qaStatusClass(status: string): string {
  const s = status.toUpperCase();
  if (s === "PASS") return "pill pill-pass";
  if (s === "WARN") return "pill pill-warn";
  if (s === "FAIL") return "pill pill-fail";
  return "pill pill-muted";
}

export default function App() {
  const [lang, setLang] = useState<Lang>("zh");
  const copy = t(lang);

  // Connection & top-level lists (Panel 1)
  const [online, setOnline] = useState<boolean>(false);
  const [apiVersion, setApiVersion] = useState<string>("");
  const [leftTab, setLeftTab] = useState<"jobs" | "manifests">("jobs");
  const [jobs, setJobs] = useState<JobSummary[]>([OFFLINE_PREVIEW_JOB]);
  const [manifests, setManifests] = useState<ManifestSummary[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string>(OFFLINE_PREVIEW_JOB.job_id);
  const [jobDetail, setJobDetail] = useState<JobDetail | null>(OFFLINE_PREVIEW_JOB);
  const [videoRevision, setVideoRevision] = useState<number>(0);

  // Logs & task state (Panel 2)
  const [logLines, setLogLines] = useState<LogLine[]>([]);
  const [taskMeta, setTaskMeta] = useState<TaskMeta>({
    status: "idle",
    chapter: null,
    exit_code: null,
    error_code: null,
  });
  const [activeTask, setActiveTask] = useState<TaskMeta | null>(null);
  const [logFilter, setLogFilter] = useState<"ALL" | "INFO" | "WARN" | "ERROR">("ALL");
  const [autoScroll, setAutoScroll] = useState<boolean>(true);
  const [copiedLogs, setCopiedLogs] = useState<boolean>(false);
  const logBoxRef = useRef<HTMLDivElement | null>(null);

  // QA Accordion (Panel 3)
  const [expandedQaId, setExpandedQaId] = useState<number | null>(null);

  // Single-chapter retake controls (Panel 4)
  const [chapter, setChapter] = useState<string>("ch01");
  const [syncStoryboard, setSyncStoryboard] = useState<boolean>(false);
  const [allowFastBeat, setAllowFastBeat] = useState<boolean>(false);
  const [forceRetake, setForceRetake] = useState<boolean>(false);
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [retakeNotice, setRetakeNotice] = useState<{ kind: "error" | "success"; text: string } | null>(null);

  const loadWorkspace = useCallback(async () => {
    try {
      const health = await checkHealth();
      setOnline(true);
      setApiVersion(health.version);
      const [jobList, manifestList] = await Promise.all([getJobs(), getManifests()]);
      setJobs(jobList);
      setManifests(manifestList);
      if (jobList.length > 0) {
        setSelectedJobId((prev) => (jobList.some((j) => j.job_id === prev) ? prev : jobList[0].job_id));
      }
    } catch {
      setOnline(false);
      setJobs([OFFLINE_PREVIEW_JOB]);
      setJobDetail(OFFLINE_PREVIEW_JOB);
      setSelectedJobId(OFFLINE_PREVIEW_JOB.job_id);
    }
  }, []);

  const contextReqIdRef = useRef<number>(0);
  const prevStatusRef = useRef<string>("idle");

  const loadJobContext = useCallback(
    async (jobId: string) => {
      if (!online || !jobId) return;
      const reqId = ++contextReqIdRef.current;
      try {
        const [detail, logsRes] = await Promise.all([getJobDetail(jobId), getJobLogs(jobId)]);
        if (reqId !== contextReqIdRef.current) return;
        setJobDetail(detail);
        setLogLines(logsRes.lines);
        setTaskMeta(logsRes.task);
        setActiveTask(logsRes.active_task);
        if (detail.chapters.length > 0) {
          setChapter((prev) =>
            detail.chapters.some((c) => c.chapter_id === prev) ? prev : detail.chapters[0].chapter_id,
          );
        }
      } catch {
        // Keep current detail if transient fetch fails
      }
    },
    [online],
  );

  useEffect(() => {
    void loadWorkspace();
  }, [loadWorkspace]);

  useEffect(() => {
    prevStatusRef.current = "idle";
    if (online && selectedJobId) {
      void loadJobContext(selectedJobId);
    }
  }, [online, selectedJobId, loadJobContext]);

  // Poll logs while a retake task is running
  useEffect(() => {
    if (!online || !selectedJobId) return;
    const isRunning = taskMeta.status === "running" || activeTask?.status === "running";
    if (!isRunning) {
      if (prevStatusRef.current === "running") {
        // Task just completed: refresh detail + bust video cache
        void loadWorkspace();
        void loadJobContext(selectedJobId);
        setVideoRevision((v) => v + 1);
      }
      prevStatusRef.current = taskMeta.status;
      return;
    }
    prevStatusRef.current = "running";
    const timer = window.setInterval(() => {
      void loadJobContext(selectedJobId);
    }, 1200);
    return () => window.clearInterval(timer);
  }, [online, selectedJobId, taskMeta.status, activeTask?.status, loadJobContext, loadWorkspace]);

  // Auto-scroll log viewer
  useEffect(() => {
    if (autoScroll && logBoxRef.current) {
      logBoxRef.current.scrollTop = logBoxRef.current.scrollHeight;
    }
  }, [logLines, autoScroll]);

  const filteredLogs = useMemo(() => {
    if (logFilter === "ALL") return logLines;
    return logLines.filter((l) => l.level.toUpperCase() === logFilter);
  }, [logLines, logFilter]);

  const cliCommandPreview = useMemo(() => {
    const dir = jobDetail?.readonly_example
      ? "./examples/first_3min_video"
      : `./jobs/${selectedJobId || "my_project"}`;
    const parts = ["knowflow", "retake", "--job-dir", dir, "--chapter", chapter || "ch01"];
    if (syncStoryboard) parts.push("--sync-storyboard");
    if (allowFastBeat) parts.push("--allow-fast-beat");
    if (forceRetake) parts.push("--force");
    parts.push("--json");
    return parts.join(" ");
  }, [jobDetail?.readonly_example, selectedJobId, chapter, syncStoryboard, allowFastBeat, forceRetake]);

  const handleCopyLogs = async () => {
    const text = filteredLogs.map((l) => `[${l.ts}] [${l.level}] ${l.message}`).join("\n");
    try {
      await navigator.clipboard.writeText(text);
      setCopiedLogs(true);
      window.setTimeout(() => setCopiedLogs(false), 1500);
    } catch {
      // Clipboard unavailable in insecure context
    }
  };

  const handleTriggerRetake = async () => {
    if (!online || !selectedJobId) return;
    setSubmitting(true);
    setRetakeNotice(null);
    try {
      const res = await triggerRetake(selectedJobId, {
        chapter: chapter.trim(),
        sync_storyboard: syncStoryboard,
        allow_fast_beat: allowFastBeat,
        force: forceRetake,
      });
      setRetakeNotice({
        kind: "success",
        text: `ACCEPTED: retake ${res.job_id} (${res.chapter})`,
      });
      await loadJobContext(selectedJobId);
    } catch (err) {
      if (err instanceof ApiError) {
        setRetakeNotice({ kind: "error", text: `[${err.errorCode}] ${err.message}` });
      } else {
        setRetakeNotice({ kind: "error", text: String(err) });
      }
    } finally {
      setSubmitting(false);
    }
  };

  const isRetakeBusy = submitting || taskMeta.status === "running" || activeTask?.status === "running";
  const videoSrc = jobDetail?.video_url ? `${jobDetail.video_url}?rev=${videoRevision}` : null;

  return (
    <div className="studio-shell">
      {/* Top Studio Bar */}
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">KF</div>
          <div>
            <h1>KnowFlow Studio</h1>
            <div className="brand-sub">
              {copy.subtitle}
              {apiVersion ? ` · v${apiVersion}` : ""}
            </div>
          </div>
        </div>

        <div className="topbar-actions">
          <span className="status-chip">
            <span className={`status-dot ${online ? "online" : "offline"}`} />
            {online ? copy.connected : copy.offlinePreview}
          </span>
          <button type="button" className="btn" onClick={() => setLang((l) => (l === "zh" ? "en" : "zh"))}>
            {lang === "zh" ? "EN" : "中文"}
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => {
              void loadWorkspace();
              if (online && selectedJobId) void loadJobContext(selectedJobId);
            }}
          >
            {copy.refresh}
          </button>
        </div>
      </header>

      {!online && <div className="banner-offline">{copy.offlineBanner}</div>}

      {/* Frozen 4-Panel Studio Grid */}
      <main className="panel-grid">
        {/* PANEL 1: Jobs & Local Import Manifests */}
        <section className="panel" aria-label="Jobs and Import Manifests">
          <div className="panel-header">
            <h2 className="panel-title">{copy.panel1Title}</h2>
            <div className="segmented" role="tablist">
              <button
                type="button"
                role="tab"
                aria-selected={leftTab === "jobs"}
                className={leftTab === "jobs" ? "active" : ""}
                onClick={() => setLeftTab("jobs")}
              >
                {copy.tabJobs} ({jobs.length})
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={leftTab === "manifests"}
                className={leftTab === "manifests" ? "active" : ""}
                onClick={() => setLeftTab("manifests")}
              >
                {copy.tabManifests} ({manifests.length})
              </button>
            </div>
          </div>

          <div className="panel-body">
            {leftTab === "jobs" ? (
              jobs.length === 0 ? (
                <div className="empty-state">{copy.noJobs}</div>
              ) : (
                <div className="item-list">
                  {jobs.map((job) => {
                    const selected = job.job_id === selectedJobId;
                    const qaClass =
                      job.qa_passed === true
                        ? job.qa_counts.WARN > 0
                          ? "pill pill-warn"
                          : "pill pill-pass"
                        : job.qa_passed === false
                          ? "pill pill-fail"
                          : "pill pill-muted";
                    const qaLabel =
                      job.qa_passed === true
                        ? `QA ${job.qa_counts.PASS}P/${job.qa_counts.WARN}W`
                        : job.qa_passed === false
                          ? `QA FAIL (${job.qa_counts.FAIL})`
                          : "NO QA";
                    return (
                      <button
                        key={job.job_id}
                        type="button"
                        className={`job-card ${selected ? "selected" : ""}`}
                        onClick={() => setSelectedJobId(job.job_id)}
                      >
                        <div className="row-between">
                          <span className="job-id">{job.job_id}</span>
                          <span className={qaClass}>{qaLabel}</span>
                        </div>
                        <div className="row-between">
                          <div className="meta-line">
                            <span className={`pill ${job.readonly_example ? "pill-info" : "pill-muted"}`}>
                              {job.readonly_example ? copy.readonlyTag : copy.localJobTag}
                            </span>
                            {job.duration_s !== null && <span>{job.duration_s.toFixed(1)}s</span>}
                            <span>
                              {job.chapter_count} {copy.chaptersLabel}
                            </span>
                          </div>
                          <div className="mini-dots" title="S2 -> S6">
                            {STAGE_KEYS.map((sk) => (
                              <span key={sk} className={`mini-dot ${job.stages[sk] ? "done" : ""}`} />
                            ))}
                          </div>
                        </div>
                      </button>
                    );
                  })}
                </div>
              )
            ) : manifests.length === 0 ? (
              <div className="empty-state">{copy.noManifests}</div>
            ) : (
              <div className="item-list">
                {manifests.map((mf) => {
                  const total = Math.max(1, mf.item_count);
                  return (
                    <div key={`${mf.manifest_id}-${mf.rel_path}`} className="job-card" style={{ cursor: "default" }}>
                      <div className="row-between">
                        <span className="job-id">{mf.manifest_id}</span>
                        <span className="pill pill-info">{copy.manifestZeroScraper}</span>
                      </div>
                      <div className="meta-line">
                        <span>
                          {mf.item_count} {copy.itemsLabel}
                        </span>
                        <span>analyzed: {mf.status_counts.analyzed}</span>
                        <span>transcribed: {mf.status_counts.transcribed}</span>
                        <span>pending: {mf.status_counts.pending}</span>
                        {mf.status_counts.failed > 0 && (
                          <span style={{ color: "var(--rose)" }}>failed: {mf.status_counts.failed}</span>
                        )}
                      </div>
                      <div className="manifest-bar">
                        <div
                          className="manifest-seg-analyzed"
                          style={{ width: `${(mf.status_counts.analyzed / total) * 100}%` }}
                        />
                        <div
                          className="manifest-seg-transcribed"
                          style={{ width: `${(mf.status_counts.transcribed / total) * 100}%` }}
                        />
                        <div
                          className="manifest-seg-pending"
                          style={{ width: `${(mf.status_counts.pending / total) * 100}%` }}
                        />
                        <div
                          className="manifest-seg-failed"
                          style={{ width: `${(mf.status_counts.failed / total) * 100}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </section>

        {/* PANEL 2: Pipeline Progress & Live Logs */}
        <section className="panel" aria-label="Pipeline Progress and Live Logs">
          <div className="panel-header">
            <h2 className="panel-title">{copy.panel2Title}</h2>
            <span
              className={
                taskMeta.status === "running"
                  ? "pill pill-info"
                  : taskMeta.status === "succeeded"
                    ? "pill pill-pass"
                    : taskMeta.status === "failed"
                      ? "pill pill-fail"
                      : "pill pill-muted"
              }
            >
              {taskMeta.status === "running"
                ? `${copy.taskRunning} · ${taskMeta.chapter ?? ""}`
                : taskMeta.status === "succeeded"
                  ? copy.taskSucceeded
                  : taskMeta.status === "failed"
                    ? `${copy.taskFailed}${taskMeta.error_code ? ` · ${taskMeta.error_code}` : ""}`
                    : copy.taskIdle}
            </span>
          </div>

          <div className="panel-body">
            <div className="stepper">
              {STAGE_KEYS.map((sk) => {
                const done = Boolean(jobDetail?.stages[sk]);
                const running = taskMeta.status === "running";
                return (
                  <div key={sk} className={`step-node ${running ? "running" : done ? "done" : ""}`}>
                    {copy.stages[sk]}
                  </div>
                );
              })}
            </div>

            <div className="log-toolbar">
              <div className="segmented">
                {(["ALL", "INFO", "WARN", "ERROR"] as const).map((lvl) => (
                  <button
                    key={lvl}
                    type="button"
                    aria-pressed={logFilter === lvl}
                    className={logFilter === lvl ? "active" : ""}
                    onClick={() => setLogFilter(lvl)}
                  >
                    {lvl === "ALL" ? copy.logAll : lvl}
                  </button>
                ))}
              </div>
              <div className="topbar-actions">
                <label className="checkbox-item">
                  <input
                    type="checkbox"
                    checked={autoScroll}
                    onChange={(e) => setAutoScroll(e.target.checked)}
                  />
                  {copy.autoScroll}
                </label>
                <button
                  type="button"
                  className="btn"
                  disabled={filteredLogs.length === 0}
                  onClick={() => void handleCopyLogs()}
                >
                  {copiedLogs ? copy.copied : copy.copyLogs}
                </button>
              </div>
            </div>

            <div ref={logBoxRef} className="log-viewer" role="log" aria-live="polite">
              {filteredLogs.length === 0 ? (
                <div className="empty-state">{copy.noLogs}</div>
              ) : (
                filteredLogs.map((line, i) => (
                  <div key={`${line.ts}-${i}`} className="log-line">
                    <span className="log-ts">{line.ts.slice(11, 19)}</span>
                    <span className={`log-lvl-${line.level.toUpperCase()}`}>[{line.level}]</span>
                    <span>{line.message}</span>
                  </div>
                ))
              )}
            </div>
          </div>
        </section>

        {/* PANEL 3: Video & 6-Gate QA Preview */}
        <section className="panel" aria-label="Video and QA Preview">
          <div className="panel-header">
            <h2 className="panel-title">{copy.panel3Title}</h2>
            {jobDetail?.qa_report && (
              <span className={jobDetail.qa_report.passed ? "pill pill-pass" : "pill pill-fail"}>
                {jobDetail.qa_report.passed ? "QA PASSED" : "QA FAILED"}
              </span>
            )}
          </div>

          <div className="panel-body">
            <div className="video-stage">
              {videoSrc ? (
                <video key={videoSrc} controls preload="metadata" src={videoSrc} />
              ) : (
                <div className="empty-state">{copy.noVideo}</div>
              )}
            </div>

            {jobDetail?.export_manifest && (
              <div className="spec-strip">
                {jobDetail.export_manifest.width && jobDetail.export_manifest.height && (
                  <span className="pill pill-muted">
                    {jobDetail.export_manifest.width}×{jobDetail.export_manifest.height} ·{" "}
                    {jobDetail.export_manifest.fps ?? 30}fps · yuv420p
                  </span>
                )}
                {jobDetail.export_manifest.loudnorm?.output_i !== undefined && (
                  <span className="pill pill-muted">
                    {jobDetail.export_manifest.loudnorm.output_i.toFixed(2)} LUFS /{" "}
                    {(jobDetail.export_manifest.loudnorm.output_tp ?? 0).toFixed(2)} dBTP
                  </span>
                )}
                {jobDetail.export_manifest.ai_label_enabled && (
                  <span className="pill pill-info">{copy.aiDisclosure}</span>
                )}
              </div>
            )}

            <div className="qa-grid">
              <div className="meta-line" style={{ fontWeight: 600 }}>
                {copy.qaGateHeader}
              </div>
              {!jobDetail?.qa_report?.checks?.length ? (
                <div className="empty-state">{copy.noQa}</div>
              ) : (
                jobDetail.qa_report.checks.map((chk) => {
                  const open = expandedQaId === chk.check_id;
                  return (
                    <div key={chk.check_id} className="qa-row">
                      <button
                        type="button"
                        aria-expanded={open}
                        className="qa-row-btn"
                        onClick={() => setExpandedQaId(open ? null : chk.check_id)}
                      >
                        <span className={qaStatusClass(chk.status)}>
                          QA#{chk.check_id} {chk.status}
                        </span>
                        <span className="qa-summary">{chk.summary}</span>
                      </button>
                      {open && chk.metrics && (
                        <pre className="qa-metrics">{JSON.stringify(chk.metrics, null, 2)}</pre>
                      )}
                    </div>
                  );
                })
              )}
            </div>
          </div>
        </section>

        {/* PANEL 4: Single-Chapter Retake Trigger */}
        <section className="panel" aria-label="Single-Chapter Retake">
          <div className="panel-header">
            <h2 className="panel-title">{copy.panel4Title}</h2>
            <span className="job-id" style={{ color: "var(--accent)" }}>
              {selectedJobId}
            </span>
          </div>

          <div className="panel-body">
            <div>
              <div className="meta-line" style={{ marginBottom: 8 }}>
                {copy.selectChapter}
              </div>
              {jobDetail && jobDetail.chapters.length > 0 ? (
                <div className="chapter-grid">
                  {jobDetail.chapters.map((ch) => (
                    <button
                      key={ch.chapter_id}
                      type="button"
                      className={`chapter-pill ${chapter === ch.chapter_id ? "active" : ""}`}
                      onClick={() => setChapter(ch.chapter_id)}
                    >
                      <span className="job-id">{ch.chapter_id}</span>
                      <span className="meta-line" style={{ fontSize: 11 }}>
                        {ch.beat_count > 0 ? `${ch.beat_count} beats` : ch.title}
                        {ch.est_dur_s !== null ? ` · ${ch.est_dur_s}s` : ""}
                      </span>
                    </button>
                  ))}
                </div>
              ) : (
                <input
                  type="text"
                  className="text-input"
                  value={chapter}
                  onChange={(e) => setChapter(e.target.value)}
                  placeholder={copy.manualChapter}
                />
              )}
            </div>

            <div className="checkbox-stack">
              <label className="checkbox-item">
                <input
                  type="checkbox"
                  checked={syncStoryboard}
                  onChange={(e) => setSyncStoryboard(e.target.checked)}
                />
                {copy.optSyncStoryboard}
              </label>
              <label className="checkbox-item">
                <input
                  type="checkbox"
                  checked={allowFastBeat}
                  onChange={(e) => setAllowFastBeat(e.target.checked)}
                />
                {copy.optAllowFastBeat}
              </label>
              <label className="checkbox-item">
                <input
                  type="checkbox"
                  checked={forceRetake}
                  onChange={(e) => setForceRetake(e.target.checked)}
                />
                {copy.optForce}
              </label>
            </div>

            <div>
              <div className="meta-line" style={{ marginBottom: 6 }}>
                {copy.cliPreview}
              </div>
              <div className="cli-box">{cliCommandPreview}</div>
            </div>

            {jobDetail?.readonly_example && <div className="empty-state">{copy.readonlyHint}</div>}

            {retakeNotice && <div className={`toast ${retakeNotice.kind}`}>{retakeNotice.text}</div>}

            <div style={{ marginTop: "auto" }}>
              <button
                type="button"
                className="btn btn-primary"
                style={{ width: "100%" }}
                disabled={!online || isRetakeBusy || Boolean(jobDetail?.readonly_example)}
                onClick={() => void handleTriggerRetake()}
              >
                {isRetakeBusy ? copy.retakeRunning : copy.triggerRetake}
              </button>
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}

import type { JobDetail, JobSummary, LogsResponse, ManifestSummary, RetakePayload } from "./types";

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      Accept: "application/json",
      ...(init?.body ? { "Content-Type": "application/json" } : {}),
      ...(init?.headers || {}),
    },
  });
  const data = (await res.json()) as T & { ok?: boolean; error_code?: string; message?: string };
  if (!res.ok) {
    const code = data?.error_code || `HTTP_${res.status}`;
    const msg = data?.message || res.statusText || "Request failed";
    throw new ApiError(res.status, code, msg);
  }
  return data;
}

export class ApiError extends Error {
  status: number;
  errorCode: string;

  constructor(status: number, errorCode: string, message: string) {
    super(message);
    this.status = status;
    this.errorCode = errorCode;
  }
}

export async function checkHealth(): Promise<{ ok: boolean; version: string }> {
  return fetchJson("/api/health");
}

export async function getJobs(): Promise<JobSummary[]> {
  const res = await fetchJson<{ ok: boolean; jobs: JobSummary[] }>("/api/jobs");
  return res.jobs;
}

export async function getManifests(): Promise<ManifestSummary[]> {
  const res = await fetchJson<{ ok: boolean; manifests: ManifestSummary[] }>("/api/manifests");
  return res.manifests;
}

export async function getJobDetail(jobId: string): Promise<JobDetail> {
  const res = await fetchJson<{ ok: boolean; job: JobDetail }>(`/api/jobs/${encodeURIComponent(jobId)}/detail`);
  return res.job;
}

export async function getJobLogs(jobId: string): Promise<LogsResponse> {
  return fetchJson<LogsResponse>(`/api/jobs/${encodeURIComponent(jobId)}/logs`);
}

export async function triggerRetake(
  jobId: string,
  payload: RetakePayload,
): Promise<{ ok: boolean; status: string; job_id: string; chapter: string }> {
  return fetchJson(`/api/jobs/${encodeURIComponent(jobId)}/retake`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

/** Built-in static preview snapshot used only when `knowflow ui` backend is offline. */
export const OFFLINE_PREVIEW_JOB: JobDetail = {
  job_id: "first_3min_video",
  readonly_example: true,
  has_video: false,
  qa_passed: true,
  qa_counts: { PASS: 5, WARN: 1, FAIL: 0 },
  duration_s: 180.0,
  chapter_count: 6,
  chapters: [
    { chapter_id: "ch01", title: "ch01", beat_count: 3, est_dur_s: 30.0 },
    { chapter_id: "ch02", title: "ch02", beat_count: 3, est_dur_s: 30.0 },
    { chapter_id: "ch03", title: "ch03", beat_count: 3, est_dur_s: 30.0 },
    { chapter_id: "ch04", title: "ch04", beat_count: 3, est_dur_s: 30.0 },
    { chapter_id: "ch05", title: "ch05", beat_count: 3, est_dur_s: 30.0 },
    { chapter_id: "ch06", title: "ch06", beat_count: 3, est_dur_s: 30.0 },
  ],
  stages: {
    s2_script: true,
    s3_storyboard: true,
    s4_voice: true,
    s5_align: true,
    s6_export: true,
  },
  updated_at: "2027-01-01T15:00:00Z",
  video_url: null,
  export_manifest: {
    width: 960,
    height: 540,
    fps: 30,
    video_duration_ms: 180000,
    audio_duration_ms: 180000,
    hardsub_enabled: false,
    ai_label_enabled: true,
    loudnorm: { output_i: -16.0, output_tp: -7.93, normalization_type: "linear" },
  },
  qa_report: {
    passed: true,
    checks: [
      { check_id: 1, name: "av_sync_and_encoding", status: "PASS", summary: "AV sync 0.0ms, yuv420p, CFR 30.00fps, +faststart OK" },
      { check_id: 2, name: "master_loudness_and_peak", status: "PASS", summary: "Master loudness OK: I=-16.00 LUFS, TP=-7.93 dBTP (linear)" },
      { check_id: 3, name: "black_frame_and_silence", status: "PASS", summary: "Zero unplanned black frames (>200ms) and zero abnormal silences (>1.5s)" },
      { check_id: 4, name: "layout_overflow_and_collision", status: "PASS", summary: "All 74 check_frames across 18 beats passed with zero overflow/collision/missing glyphs" },
      { check_id: 5, name: "whitelist_aware_freeze", status: "WARN", summary: "1 non-whitelisted freeze interval(s) > 2.5s detected (stub_dev)" },
      { check_id: 6, name: "dual_disclosure_and_license", status: "PASS", summary: "Dual AI disclosure (visual badge + MP4 metadata) and license gate passed" },
    ],
  },
};

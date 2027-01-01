export type Lang = "zh" | "en";

export interface ChapterMeta {
  chapter_id: string;
  title: string;
  beat_count: number;
  est_dur_s: number | null;
}

export interface StageFlags {
  s2_script: boolean;
  s3_storyboard: boolean;
  s4_voice: boolean;
  s5_align: boolean;
  s6_export: boolean;
}

export interface QaCounts {
  PASS: number;
  WARN: number;
  FAIL: number;
}

export interface JobSummary {
  job_id: string;
  readonly_example: boolean;
  has_video: boolean;
  qa_passed: boolean | null;
  qa_counts: QaCounts;
  duration_s: number | null;
  chapter_count: number;
  chapters: ChapterMeta[];
  stages: StageFlags;
  updated_at: string;
  video_url: string | null;
}

export interface QaCheck {
  check_id: number;
  name: string;
  status: "PASS" | "WARN" | "FAIL" | string;
  severity_on_fail?: string;
  summary: string;
  metrics?: Record<string, unknown>;
}

export interface QaReport {
  schema_version?: string;
  job_id?: string;
  prod_mode?: boolean;
  passed: boolean;
  checks: QaCheck[];
  warnings?: string[];
}

export interface ExportManifest {
  width?: number;
  height?: number;
  fps?: number;
  video_duration_ms?: number;
  audio_duration_ms?: number;
  hardsub_enabled?: boolean;
  ai_label_enabled?: boolean;
  loudnorm?: {
    output_i?: number;
    output_tp?: number;
    normalization_type?: string;
  };
}

export interface JobDetail extends JobSummary {
  qa_report: QaReport | null;
  export_manifest: ExportManifest | null;
}

export interface ManifestSummary {
  manifest_id: string;
  rel_path: string;
  source_label: string;
  item_count: number;
  status_counts: {
    pending: number;
    transcribed: number;
    analyzed: number;
    failed: number;
  };
  updated_at: string;
}

export interface LogLine {
  ts: string;
  level: "INFO" | "WARN" | "ERROR" | "PASS" | string;
  message: string;
}

export interface TaskMeta {
  status: "idle" | "running" | "succeeded" | "failed" | string;
  job_id?: string;
  chapter: string | null;
  started_at?: string | null;
  finished_at?: string | null;
  exit_code: number | null;
  error_code: string | null;
}

export interface LogsResponse {
  ok: boolean;
  job_id: string;
  task: TaskMeta;
  active_task: TaskMeta | null;
  lines: LogLine[];
}

export interface RetakePayload {
  chapter: string;
  sync_storyboard: boolean;
  allow_fast_beat: boolean;
  force: boolean;
}

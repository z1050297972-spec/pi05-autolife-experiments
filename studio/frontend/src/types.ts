export type NavView =
  | "training"
  | "data"
  | "calibration"
  | "verification"
  | "deploy";

export type ThemeMode = "light" | "dark";

export interface GpuInfo {
  index: number;
  name: string;
  memory_used_mb: number;
  memory_total_mb: number;
  memory_used_gb: number;
  memory_total_gb: number;
  utilization_pct: number;
  temperature_c: number;
}

export interface GitInfo {
  repo_name: string;
  repo_root: string;
  branch: string;
  commit: string;
  dirty_files: number;
}

export interface WorkstationServiceStatus {
  online: boolean;
  auth_required?: boolean;
  port: number;
  latency_ms: number | null;
  health: Record<string, unknown> | null;
}

export interface TrainingPoint {
  timestamp: string;
  step: number;
  step_label: string;
  loss: number;
  grad_norm: number;
  lr: number;
  step_s: number | null;
  mem_gb: number | null;
}

export interface CheckpointInfo {
  name: string;
  run_dir?: string;
  path: string;
  has_pretrained: boolean;
  has_ema: boolean;
  has_deploy_meta: boolean;
  state_format?: string | null;
  chunk_size?: number | null;
  calibration_fingerprint?: string | null;
  virtual_camera_enabled?: boolean | null;
}

export interface TrainingRun {
  id: string;
  log_file: string;
  output_dir: string | null;
  pid: number | null;
  status: "running" | "completed";
  updated_at: number;
  latest_step: number;
  total_steps: number;
  progress_pct: number;
  elapsed: string;
  eta: string;
  sec_per_step: number | null;
  latest_loss: number | null;
  latest_lr: number | null;
  latest_grad_norm: number | null;
  latest_mem_gb: number | null;
  points: TrainingPoint[];
  tail_lines: string[];
  checkpoints: CheckpointInfo[];
}

export interface TrainingScript {
  name: string;
  path: string;
  description: string;
}

export interface DatasetInfo {
  name: string;
  path: string;
  kind: "lerobot_pi05" | "raw_pika";
  mode: string;
  episodes: number | null;
  episode_dirs?: string[];
  frames: number | null;
  fps: number | null;
  cameras: string[];
  has_chunk_stats: boolean;
  has_deploy_meta?: boolean;
  state_format?: string | null;
  chunk_size?: number | null;
  virtual_camera?: boolean | null;
  virtual_camera_mode?: string | null;
  calibration_fingerprint?: string | null;
}

export interface VectorQuantiles20D {
  min?: number[];
  max?: number[];
  mean?: number[];
  std?: number[];
  q01?: number[];
  q10?: number[];
  q50?: number[];
  q90?: number[];
  q99?: number[];
  count?: number | number[];
}

export interface Dataset20DStats {
  dataset_name: string;
  dataset_path: string;
  is_chunk_anchored: boolean;
  state_format?: string | null;
  mode?: string | null;
  chunk_size?: number | null;
  calibration_fingerprint?: string | null;
  virtual_camera_enabled?: boolean | null;
  virtual_camera_mode?: string | null;
  meta: Record<string, unknown>;
  observation_state: VectorQuantiles20D;
  action: VectorQuantiles20D;
}

export interface StageReport {
  id: string;
  title: string;
  status: string;
  report_path: string | null;
  updated_at: number | null;
  summary: { k: string; v: string }[];
  report: Record<string, unknown>;
}

export interface MediaArtifact {
  name: string;
  stage: string;
  rel_path: string;
  url: string;
  ext: string;
}

export interface RrdArtifact {
  name: string;
  rel_path: string;
  size_mb: number;
}

export interface RolloutStepTelemetry {
  frame_seq: number;
  payload_kb: number;
  rtt_ms?: number | null;
  infer_ms?: number | null;
  clipped_steps?: number;
  rejected_steps?: number;
}

export interface RolloutFrameSet {
  step: string;
  seq?: number;
  head: string;
  left_wrist: string;
  right_wrist: string;
  telemetry?: RolloutStepTelemetry | null;
}

export interface RolloutSession {
  name: string;
  rel_path: string;
  frame_count: number;
  frames: RolloutFrameSet[];
  summary: Record<string, any>;
}

export interface JobSummary {
  id: string;
  action: string;
  title: string;
  command: string;
  status: "running" | "passed" | "failed" | "cancelled";
  started_at: number;
  ended_at: number | null;
  duration_s: number;
  exit_code: number | null;
  dangerous: boolean;
  line_count: number;
  lines?: string[];
}

export interface ConfigBlob {
  path: string;
  data: Record<string, any>;
}

export interface AutolifeSnapshot {
  path: string;
  node_id: string;
  captured_at_wall_s: number | null;
  sync_delta_ms: number | null;
  left_pos_m: [number, number, number];
  left_quat_xyzw: [number, number, number, number] | null;
  right_pos_m: [number, number, number];
  right_quat_xyzw: [number, number, number, number] | null;
  head_pos_m: [number, number, number] | null;
  head_quat_xyzw: [number, number, number, number] | null;
  left_gripper_01: number | null;
  right_gripper_01: number | null;
  neck_deg: [number, number, number] | null;
  leg_waist_deg: [number, number, number, number] | null;
  left_arm_deg: number[] | null;
  right_arm_deg: number[] | null;
  bimanual_wrist_sep_mm: number;
}

export interface OverviewPayload {
  timestamp: number;
  git: GitInfo;
  gpus: GpuInfo[];
  services?: {
    workstation_inference?: WorkstationServiceStatus;
  };
  configs: {
    workstation: ConfigBlob;
    robot: ConfigBlob;
    virtual_camera?: ConfigBlob;
    gripper_mapping?: ConfigBlob;
    robot_posture?: ConfigBlob;
    embodiment: ConfigBlob;
  };
  autolife_snapshot?: AutolifeSnapshot | null;
  training: {
    runs: TrainingRun[];
    scripts: TrainingScript[];
    all_checkpoints?: CheckpointInfo[];
  };
  datasets: DatasetInfo[];
  verification: {
    stages: StageReport[];
    media: MediaArtifact[];
    rrds: RrdArtifact[];
  };
  rollouts: RolloutSession[];
  jobs: JobSummary[];
  test_modules: string[];
}

export interface ConfirmRequest {
  title: string;
  description: string;
  checks: string[];
  action: string;
  params: Record<string, unknown>;
  dangerLabel: string;
}

export interface LightboxItem {
  url: string;
  title: string;
  relPath?: string;
}

export interface ToastItem {
  id: string;
  kind: "info" | "success" | "warn" | "error";
  message: string;
}

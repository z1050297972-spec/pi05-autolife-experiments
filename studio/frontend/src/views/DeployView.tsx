import { AlertTriangle, Copy, Square } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { artifactUrl, copyToClipboard } from "../api/client";
import { ExecutionStream } from "../components/ExecutionStream";
import { NumericInput } from "../components/NumericInput";
import { SafetyEnvelopeSvg } from "../components/SafetyEnvelopeSvg";
import type {
  ConfirmRequest,
  JobSummary,
  LightboxItem,
  OverviewPayload,
  RolloutFrameSet,
} from "../types";

interface Props {
  overview: OverviewPayload;
  preselectedCheckpoint: string;
  jobs: JobSummary[];
  expandedJobId: string | null;
  focusSeq: number;
  onSelectJob: (id: string | null) => void;
  onCancelJob: (id: string) => void;
  onDeleteJob: (id: string) => void;
  onClearFinished: () => void;
  onStartSafeJob: (action: string, params?: Record<string, unknown>) => void;
  onRequestConfirm: (req: ConfirmRequest) => void;
  onInspectGallery: (items: LightboxItem[], index: number) => void;
  onToast: (kind: "info" | "success" | "warn" | "error", msg: string) => void;
}

export function DeployView({
  overview,
  preselectedCheckpoint,
  jobs,
  expandedJobId,
  focusSeq,
  onSelectJob,
  onCancelJob,
  onDeleteJob,
  onClearFinished,
  onStartSafeJob,
  onRequestConfirm,
  onInspectGallery,
  onToast,
}: Props) {
  const wsCfg = overview.configs.workstation.data || {};
  const rbCfg = overview.configs.robot.data || {};
  const rollout = rbCfg.rollout || {};
  const safety = rbCfg.safety || {};
  const wsSvc = overview.services?.workstation_inference;

  const baseCheckpoints = useMemo(() => {
    if (overview.training.all_checkpoints && overview.training.all_checkpoints.length > 0) {
      return overview.training.all_checkpoints.map((c) => ({
        label: `${(c.run_dir || "train").replace(/^pi05_/, "")} / ${c.name}`,
        path: c.path,
      }));
    }
    return overview.training.runs.flatMap((r) =>
      r.checkpoints.map((c) => ({
        label: `${r.id} / ${c.name}`,
        path: c.path,
      }))
    );
  }, [overview.training.all_checkpoints, overview.training.runs]);

  const [device, setDevice] = useState(wsCfg.model?.device || "cuda:0");
  const [port, setPort] = useState(Number(wsCfg.server?.port || 8080));
  const [inferSteps, setInferSteps] = useState(Number(wsCfg.model?.num_inference_steps || 10));
  const [checkpoint, setCheckpoint] = useState(preselectedCheckpoint || baseCheckpoints[0]?.path || "");
  const [cmdStyle, setCmdStyle] = useState<"launcher" | "direct">("launcher");
  const [robotMode, setRobotMode] = useState<"dry_run" | "step_confirm" | "closed_loop_safe">("dry_run");
  const [robotSteps, setRobotSteps] = useState(5);
  const [kExec, setKExec] = useState(Number(rollout.k_exec || 8));
  const [hz, setHz] = useState(Number(rollout.hz || 10));
  const [stateFormat, setStateFormat] = useState<string>(
    rollout.state_format || "canonical_inter_hand_e_star_20d"
  );
  const [robotHost, setRobotHost] = useState("ubuntu@10.1.244.50");

  const allCheckpoints = useMemo(() => {
    if (!checkpoint || baseCheckpoints.some((c) => c.path === checkpoint)) {
      return baseCheckpoints;
    }
    return [{ label: `custom / ${checkpoint.split("/").slice(-2).join("/")}`, path: checkpoint }, ...baseCheckpoints];
  }, [baseCheckpoints, checkpoint]);

  useEffect(() => {
    if (preselectedCheckpoint) {
      setCheckpoint(preselectedCheckpoint);
    }
  }, [preselectedCheckpoint]);

  const runningDeployJobs = jobs.filter(
    (j) =>
      j.status === "running" &&
      (j.action === "robot_client_dry_run" || j.action === "workstation_server_start")
  );

  const yamlDefaultSteps = Number(wsCfg.model?.num_inference_steps || 10);
  const yamlDefaultCkpt =
    typeof wsCfg.model?.checkpoint === "string" ? wsCfg.model.checkpoint.trim() : "";
  const resolvedCkpt = checkpoint || yamlDefaultCkpt;
  const cleanHost = robotHost.trim();
  const safeHost = /^[a-zA-Z0-9._@-]+$/.test(cleanHost) ? cleanHost : "";
  const tokenExpr =
    'PI05_INFER_TOKEN="${PI05_INFER_TOKEN:-$(tr -d \'\\r\\n\' < ~/.config/pi05_rollout/token 2>/dev/null || echo local-dev-token)}"';

  const directServerCmd =
    device === "cpu"
      ? `${tokenExpr} HF_HUB_OFFLINE=1 python inference/workstation/server.py --config config/workstation_pi05.yaml --host 0.0.0.0 --mock-model --port ${port} --num-inference-steps ${inferSteps}`
      : `${tokenExpr} HF_HUB_OFFLINE=1 python inference/workstation/server.py --config config/workstation_pi05.yaml --host 0.0.0.0 --device ${device} --port ${port} --num-inference-steps ${inferSteps}${resolvedCkpt ? ` --checkpoint "${resolvedCkpt}"` : ""}`;

  const serverExtraArgs: string[] = [];
  if (device === "cpu") serverExtraArgs.push("--mock-model");
  if (inferSteps !== yamlDefaultSteps) {
    serverExtraArgs.push(`--num-inference-steps ${inferSteps}`);
  }
  const launcherServerCmd =
    device === "cpu" && !resolvedCkpt
      ? directServerCmd
      : `bash scripts/launch_real_rollout.sh server --device ${device} --port ${port}${resolvedCkpt ? ` --checkpoint "${resolvedCkpt}"` : ""}${serverExtraArgs.length > 0 ? ` -- ${serverExtraArgs.join(" ")}` : ""}`;
  const serverCmdPreview = cmdStyle === "launcher" ? launcherServerCmd : directServerCmd;

  const launcherSubcmd =
    robotMode === "dry_run" ? "dry" : robotMode === "step_confirm" ? "step" : "run";
  const clientExtraArgs: string[] = [];
  if (robotMode === "step_confirm") {
    clientExtraArgs.push(`--k-exec ${kExec}`);
  }
  clientExtraArgs.push(`--state-format ${stateFormat}`);
  const launcherClientCmd = `bash scripts/launch_real_rollout.sh ${launcherSubcmd}${safeHost ? ` --robot-host ${safeHost}` : ""} --port ${port} --steps ${robotSteps}${robotMode !== "step_confirm" ? ` --k-exec ${kExec}` : ""} --hz ${hz}${clientExtraArgs.length > 0 ? ` -- ${clientExtraArgs.join(" ")}` : ""}`;
  const directClientCmd = `${tokenExpr} /home/ubuntu/miniconda3/envs/robot_env/bin/python inference/robot/client.py --config config/robot_autolife_umi_ego.yaml --server-url http://127.0.0.1:${port} --mode ${robotMode} --steps ${robotSteps} --k-exec ${kExec} --hz ${hz} --state-format ${stateFormat}${robotMode === "dry_run" ? " --mock-camera --mock-robot --no-strict-init-state" : ""}`;
  const clientCmdPreview = cmdStyle === "launcher" ? launcherClientCmd : directClientCmd;

  const handleStartServer = () => {
    onRequestConfirm({
      title: `启动 RTX 3090 推理服务 (${device}:${port})`,
      description:
        "将在本地工作站启动 aiohttp GPU 推理服务端（C2 二进制协议 + 单卡互斥锁 + 429 背压）。",
      checks: [
        `目标设备：${device}，监听端口：${port}，Flow Matching 去噪步数：${inferSteps}`,
        `Checkpoint：${checkpoint || "使用 workstation_pi05.yaml 默认路径"}`,
        "离线模式 HF_HUB_OFFLINE=1 自动开启。",
      ],
      action: "workstation_server_start",
      params: {
        device,
        port,
        num_inference_steps: inferSteps,
        checkpoint,
      },
      dangerLabel: "确认启动推理服务",
    });
  };

  const handleSyncLive = () => {
    onRequestConfirm({
      title: "按白名单同步至 AutoLife 310",
      description: `即将向 ${robotHost} 正式执行 scripts/sync_to_310.sh（建议先执行 --dry-run 核对清单）。`,
      checks: [
        "仅同步白名单内的机载运行时模块（零 torch / 零 lerobot / 零 studio / 排除 workstation_pi05.yaml）",
        "完整保护机载 inference/rollouts/ 遥测与留存图像目录",
        "同步后自动执行机载文件清单核验",
      ],
      action: "sync_310_live",
      params: { host: robotHost },
      dangerLabel: "确认正式同步至 310",
    });
  };

  const handleRunClient = () => {
    const clientParams = {
      mode: robotMode,
      steps: robotSteps,
      k_exec: kExec,
      hz,
      state_format: stateFormat,
      port,
    };
    if (robotMode === "dry_run") {
      onStartSafeJob("robot_client_dry_run", clientParams);
      return;
    }
    onRequestConfirm({
      title: `高风险真机控制：${robotMode}`,
      description:
        "即将脱离 dry_run 影子模式进入真机控制。注意：step_confirm 需要交互式终端确认，真机实测推荐复制下方命令在 AutoLife 310 SSH 终端运行。",
      checks: [
        `执行模式：${robotMode}，总 chunk 步数：${robotSteps}（k_exec=${kExec}, ${hz} Hz, ${stateFormat}）`,
        `安全围栏：ws_min=${JSON.stringify(safety.ws_min_m)} / table_height_m=${safety.table_height_m ?? 0.76}m`,
        `任务提示词：${rollout.task || "未配置"}`,
        `强制真实 Stage 5 围栏：require_real_stage5=${String(safety.require_real_stage5 ?? true)}`,
      ],
      action: "robot_client_dry_run",
      params: clientParams,
      dangerLabel: `确认启动 ${robotMode}`,
    });
  };

  const pickPreview = (f?: RolloutFrameSet) =>
    f?.head || f?.left_wrist || f?.right_wrist || "";

  const rolloutGallery: LightboxItem[] = overview.rollouts
    .filter((r) => Boolean(pickPreview(r.frames[0])))
    .map((r) => ({
      url: artifactUrl(pickPreview(r.frames[0])),
      title: `${r.name} · ${r.frames[0].step}`,
      relPath: r.rel_path,
    }));

  return (
    <div className="main-pane">
      <div className="main-scroll">
        {runningDeployJobs.length > 0 && (
          <div className="estop-banner">
            <span className="mono" style={{ fontSize: 12 }}>
              ACTIVE: {runningDeployJobs.map((j) => j.title).join(" / ")}
            </span>
            <button
              className="btn btn-danger"
              onClick={() => runningDeployJobs.forEach((j) => onCancelJob(j.id))}
            >
              <Square size={10} fill="currentColor" /> 急停 (SIGINT)
            </button>
          </div>
        )}

        <div className="view-header">
          <div className="view-title-block">
            <div className="eyebrow">05 / Dual-End Inference Deployment</div>
            <h1 className="serif-title">工作站与 AutoLife 310 双端部署</h1>
            <div className="view-subtitle">
              <span className={`dot ${wsSvc?.online ? "sage" : "muted"}`} />
              <span>
                {wsSvc?.online
                  ? `3090 推理服在线 (:${wsSvc.port}, ${wsSvc.latency_ms}ms)`
                  : `3090 推理服未运行`}
                {" · "}C2 二进制协议 · C1 四重围栏
              </span>
            </div>
          </div>
          <div className="header-actions">
            <div style={{ display: "inline-flex", gap: 2, marginRight: 4 }}>
              <button
                className={`mini-pill mono ${cmdStyle === "launcher" ? "active" : ""}`}
                onClick={() => setCmdStyle("launcher")}
                title="生成 scripts/launch_real_rollout.sh 双终端一键真机命令"
              >
                launch_real_rollout
              </button>
              <button
                className={`mini-pill mono ${cmdStyle === "direct" ? "active" : ""}`}
                onClick={() => setCmdStyle("direct")}
                title="生成底层 Python server.py / client.py 直调命令"
              >
                python 直调
              </button>
            </div>
            <button
              className="btn"
              onClick={() => onStartSafeJob("sync_310_dry_run", { host: robotHost })}
            >
              同步预演 (--dry-run)
            </button>
            <button className="btn btn-primary" onClick={handleSyncLive}>
              正式同步至 310
            </button>
          </div>
        </div>

        <div className="metric-strip">
          <div className="metric-cell">
            <span className="metric-label">Denoise Steps</span>
            <div className="metric-value-row">
              <span className="metric-value">{inferSteps}</span>
              <span className="metric-sub mono">{device}</span>
            </div>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Control Cadence</span>
            <div className="metric-value-row">
              <span className="metric-value">{hz}</span>
              <span className="metric-sub mono">Hz · k={kExec}</span>
            </div>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Table Datum</span>
            <div className="metric-value-row">
              <span className="metric-value">{safety.table_height_m ?? 0.76}</span>
              <span className="metric-sub">m</span>
            </div>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Rollout Logs</span>
            <div className="metric-value-row">
              <span className="metric-value">{overview.rollouts.length}</span>
              <span className="metric-sub">sessions</span>
            </div>
          </div>
        </div>

        {stateFormat === "canonical_c_e_star_20d" && (
          <div className="guardrail-note">
            <AlertTriangle size={14} style={{ flexShrink: 0 }} />
            <span>
              旧版头摄系 <code className="mono">canonical_c_e_star_20d</code> 需要头部位姿或完整的颈部和腰腿关节角。请确认所选格式与训练权重一致。
            </span>
          </div>
        )}

        {stateFormat === "canonical_init_e_star_20d" && (
          <div className="guardrail-note">
            <AlertTriangle size={14} style={{ flexShrink: 0 }} />
            <span>
              <code className="mono">canonical_init_e_star_20d</code> 以 <code className="mono">t=0</code> 起手双腕位姿自锚定（无需头部 FK），须与该 Checkpoint 的训练契约一致。
            </span>
          </div>
        )}

        <div className="equal-grid">
          {/* Workstation 3090 Card */}
          <div className="hero-card">
            <div className="hero-card-header">
              <span className="mono" style={{ fontSize: 11, letterSpacing: "0.06em", textTransform: "uppercase", color: "var(--text-muted)" }}>
                Workstation · RTX 3090 Server
              </span>
              <span className={`meta-chip ${wsSvc?.online ? "sage" : ""}`}>
                {wsSvc?.online ? "Online" : "Idle"}
              </span>
            </div>
            <div className="hero-card-body" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
              <div className="kv-list">
                <div className="kv-row">
                  <span className="kv-key">Checkpoint</span>
                  <select
                    className="chip-select mono"
                    style={{ maxWidth: 230 }}
                    value={checkpoint}
                    onChange={(e) => setCheckpoint(e.target.value)}
                  >
                    <option value="">YAML default</option>
                    {allCheckpoints.map((c) => (
                      <option key={c.path} value={c.path}>
                        {c.label}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="kv-row">
                  <span className="kv-key">Device / Port</span>
                  <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                    <select
                      className="chip-select mono"
                      value={device}
                      onChange={(e) => setDevice(e.target.value)}
                    >
                      <option value="cuda:0">cuda:0</option>
                      <option value="cuda:1">cuda:1</option>
                      <option value="cpu">cpu (mock)</option>
                    </select>
                    <NumericInput
                      value={port}
                      min={1024}
                      max={65535}
                      width={72}
                      title="监听端口"
                      onChange={setPort}
                    />
                  </div>
                </div>
                <div className="kv-row">
                  <span className="kv-key">Denoising Steps</span>
                  <NumericInput
                    value={inferSteps}
                    min={1}
                    max={100}
                    width={72}
                    title="Flow Matching 步数"
                    onChange={setInferSteps}
                  />
                </div>
              </div>

              <div className="cmd-preview">
                <span className="mono">{serverCmdPreview}</span>
                <button
                  className="icon-btn"
                  onClick={async () => {
                    const ok = await copyToClipboard(serverCmdPreview);
                    onToast(ok ? "success" : "error", ok ? "已复制服务端命令" : "复制失败");
                  }}
                >
                  <Copy size={12} />
                </button>
              </div>

              <button className="btn btn-primary" style={{ justifyContent: "center" }} onClick={handleStartServer}>
                启动推理服务端
              </button>
            </div>
          </div>

          {/* AutoLife 310 Client Card */}
          <div className="hero-card">
            <div className="hero-card-header">
              <span className="mono" style={{ fontSize: 11, letterSpacing: "0.06em", textTransform: "uppercase", color: "var(--text-muted)" }}>
                AutoLife 310 · Progressive Gate
              </span>
              <span className={`meta-chip ${robotMode === "dry_run" ? "sage" : "danger"}`}>
                {robotMode}
              </span>
            </div>
            <div className="hero-card-body" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
              <div className="kv-list">
                <div className="kv-row">
                  <span className="kv-key">Robot SSH</span>
                  <input
                    className="chip-input mono"
                    style={{ width: 175 }}
                    value={robotHost}
                    onChange={(e) => setRobotHost(e.target.value)}
                  />
                </div>
                <div className="kv-row">
                  <span className="kv-key">Safety Level</span>
                  <select
                    className="chip-select mono"
                    value={robotMode}
                    onChange={(e) => {
                      const nextMode = e.target.value as
                        | "dry_run"
                        | "step_confirm"
                        | "closed_loop_safe";
                      setRobotMode(nextMode);
                      if (nextMode === "step_confirm") {
                        setHz(0.5);
                      } else if (hz < 1) {
                        setHz(Number(rollout.hz || 10));
                      }
                    }}
                  >
                    <option value="dry_run">L0 · dry_run</option>
                    <option value="step_confirm">L1 · step_confirm</option>
                    <option value="closed_loop_safe">L2 · closed_loop_safe</option>
                  </select>
                </div>
                <div className="kv-row">
                  <span className="kv-key">State Format</span>
                  <select
                    className="chip-select mono"
                    style={{ maxWidth: 210 }}
                    value={stateFormat}
                    onChange={(e) => setStateFormat(e.target.value)}
                  >
                    <option value="canonical_inter_hand_e_star_20d">inter_hand (20D)</option>
                    <option value="canonical_init_e_star_20d">init_anchored (20D)</option>
                    <option value="canonical_c_e_star_20d">head_cam C (legacy)</option>
                  </select>
                </div>
                <div className="kv-row">
                  <span className="kv-key">Chunks / k / Hz</span>
                  <div style={{ display: "flex", gap: 5 }}>
                    <NumericInput value={robotSteps} min={1} max={500} width={54} title="Chunks" onChange={setRobotSteps} />
                    <NumericInput value={kExec} min={1} max={50} width={50} title="k_exec" onChange={setKExec} />
                    <NumericInput value={hz} min={0.5} max={20} integer={false} width={54} title="Hz" onChange={setHz} />
                  </div>
                </div>
              </div>

              <div className="cmd-preview">
                <span className="mono">{clientCmdPreview}</span>
                <button
                  className="icon-btn"
                  onClick={async () => {
                    const ok = await copyToClipboard(clientCmdPreview);
                    onToast(ok ? "success" : "error", ok ? "已复制机载命令" : "复制失败");
                  }}
                >
                  <Copy size={12} />
                </button>
              </div>

              <button
                className={`btn ${robotMode === "dry_run" ? "" : "btn-danger"}`}
                style={{ justifyContent: "center" }}
                onClick={handleRunClient}
              >
                {robotMode === "dry_run" ? "运行 Level 0 影子联调" : `进入 ${robotMode} 安全确认`}
              </button>
            </div>
          </div>
        </div>

        <SafetyEnvelopeSvg
          wsMinM={safety.ws_min_m}
          wsMaxM={safety.ws_max_m}
          tableHeightM={safety.table_height_m ?? 0.76}
          snapshot={overview.autolife_snapshot}
        />

        {overview.rollouts.length > 0 && (
          <div className="hero-card">
            <div className="hero-card-header">
              <span className="mono" style={{ fontSize: 11, letterSpacing: "0.06em", textTransform: "uppercase", color: "var(--text-muted)" }}>
                Rollout Telemetry Archive ({overview.rollouts.length})
              </span>
              <span className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                Protected by sync_to_310.sh
              </span>
            </div>
            <div className="hero-card-body">
              <div className="proof-grid">
                {overview.rollouts.map((r) => {
                  const preview = pickPreview(r.frames[0]);
                  const galleryIdx = rolloutGallery.findIndex((g) => g.relPath === r.rel_path);
                  const sum = r.summary || {};
                  return (
                    <div
                      key={r.name}
                      className="proof-card"
                      onClick={() =>
                        preview && galleryIdx >= 0 && onInspectGallery(rolloutGallery, galleryIdx)
                      }
                    >
                      {preview ? (
                        <img src={artifactUrl(preview)} alt={r.name} />
                      ) : (
                        <div className="empty-box" style={{ height: 136 }}>
                          无留存 JPG
                        </div>
                      )}
                      <div className="proof-caption" style={{ flexDirection: "column", alignItems: "stretch", gap: 3 }}>
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                          <span className="mono" style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", color: "var(--text-primary)" }}>
                            {r.name}
                          </span>
                          <span className="mono" style={{ fontSize: 10.5, color: "var(--text-muted)" }}>
                            {r.frame_count}f
                          </span>
                        </div>
                        {(Boolean(sum.mode) ||
                          (typeof sum.rtt_ms_mean === "number" && Number.isFinite(sum.rtt_ms_mean)) ||
                          (typeof sum.total_clipped_steps === "number" && Number.isFinite(sum.total_clipped_steps))) && (
                          <div className="mono" style={{ fontSize: 10.5, color: "var(--text-muted)", display: "flex", gap: 8 }}>
                            {sum.mode && <span>{sum.mode}</span>}
                            {typeof sum.rtt_ms_mean === "number" && Number.isFinite(sum.rtt_ms_mean) && (
                              <span>{sum.rtt_ms_mean.toFixed(0)}ms</span>
                            )}
                            {typeof sum.total_clipped_steps === "number" && Number.isFinite(sum.total_clipped_steps) && (
                              <span>clamp {sum.total_clipped_steps}</span>
                            )}
                          </div>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        )}

        <ExecutionStream
          viewId="deploy"
          jobs={jobs}
          expandedJobId={expandedJobId}
          focusSeq={focusSeq}
          onSelectJob={onSelectJob}
          onCancelJob={onCancelJob}
          onDeleteJob={onDeleteJob}
          onClearFinished={onClearFinished}
          onToast={onToast}
        />
      </div>
    </div>
  );
}

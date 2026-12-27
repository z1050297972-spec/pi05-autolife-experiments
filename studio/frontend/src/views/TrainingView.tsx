import {
  ArrowRight,
  ArrowUp,
  ChevronLeft,
  ChevronRight,
  Copy,
  Pause,
  Play,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { artifactUrl, copyToClipboard } from "../api/client";
import { ExecutionStream } from "../components/ExecutionStream";
import { LossChart } from "../components/LossChart";
import { Pose20DLens } from "../components/Pose20DLens";
import type { ConfirmRequest, JobSummary, LightboxItem, OverviewPayload } from "../types";

interface Props {
  overview: OverviewPayload;
  selectedRunId: string;
  onSelectRunId: (id: string) => void;
  busyAction: string | null;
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
  onDeployCheckpoint: (ckptPath: string) => void;
  onToast: (kind: "info" | "success" | "warn" | "error", msg: string) => void;
}

const SLASH_COMMANDS = [
  { cmd: "/dry-run", desc: "对选中数据集运行零 GPU 端到端预检" },
  { cmd: "/pytest-train", desc: "运行 train 模块单元测试" },
  { cmd: "/e2e", desc: "运行 Stage 1→5 闭环仿真回放" },
  { cmd: "/sync-dry", desc: "预演 AutoLife 310 机载白名单同步 (--dry-run)" },
  { cmd: "/c1-mock", desc: "运行 C1 安全围栏 Mock 7 项验收" },
];

function shortDsName(name: string): string {
  return name.replace(/_lerobot_pi05$/, "");
}

export function TrainingView({
  overview,
  selectedRunId,
  onSelectRunId,
  busyAction,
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
  onDeployCheckpoint,
  onToast,
}: Props) {
  const runs = overview.training.runs;
  const lerobotDatasets = useMemo(
    () => overview.datasets.filter((d) => d.kind === "lerobot_pi05"),
    [overview.datasets]
  );
  const rolloutsWithFrames = useMemo(
    () => overview.rollouts.filter((r) => r.frames.length > 0),
    [overview.rollouts]
  );

  const [heroTab, setHeroTab] = useState<"curve" | "pose20d" | "cameras" | "checkpoints">("curve");
  const [selectedDataset, setSelectedDataset] = useState<string>(lerobotDatasets[0]?.path || "");
  const [daPreset, setDaPreset] = useState<string>("v3_virtual_cam");
  const [selectedScript, setSelectedScript] = useState<string>(
    overview.training.scripts[overview.training.scripts.length - 1]?.name || ""
  );
  const [rolloutName, setRolloutName] = useState<string>(rolloutsWithFrames[0]?.name || "");
  const [frameIdx, setFrameIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [commandInput, setCommandInput] = useState("");
  const [slashOpen, setSlashOpen] = useState(false);
  const [slashIdx, setSlashIdx] = useState(0);

  useEffect(() => {
    if (!selectedDataset && lerobotDatasets[0]) {
      setSelectedDataset(lerobotDatasets[0].path);
    }
  }, [lerobotDatasets, selectedDataset]);

  const activeRun = runs.find((r) => r.id === selectedRunId) || runs[0] || null;
  const activeRollout =
    rolloutsWithFrames.find((r) => r.name === rolloutName) || rolloutsWithFrames[0] || null;
  const safeFrameIdx = activeRollout
    ? Math.min(frameIdx, Math.max(0, activeRollout.frames.length - 1))
    : 0;
  const activeFrame = activeRollout?.frames[safeFrameIdx] || null;

  useEffect(() => {
    if (!playing || !activeRollout || activeRollout.frames.length <= 1) return;
    const t = window.setInterval(() => {
      setFrameIdx((idx) => (idx + 1) % activeRollout.frames.length);
    }, 550);
    return () => window.clearInterval(t);
  }, [playing, activeRollout]);

  const firstLoss = activeRun?.points[0]?.loss;
  const lastLoss = activeRun?.latest_loss;
  const lossDropPct =
    firstLoss && lastLoss && firstLoss > 0
      ? (((lastLoss - firstLoss) / firstLoss) * 100).toFixed(1)
      : null;

  const gpuUsed = overview.gpus.reduce((s, g) => s + g.memory_used_gb, 0);
  const gpuBusy = overview.gpus.some((g) => g.utilization_pct > 50);

  const handleDryRun = () => {
    const target = selectedDataset || lerobotDatasets[0]?.path;
    if (!target) {
      onToast("warn", "未找到可用的 LeRobot π0.5 数据集");
      return;
    }
    onStartSafeJob("train_dry_run", {
      dataset_root: target,
      domain_adapt: daPreset !== "off",
      da_preset: daPreset === "off" ? "v2_vis_servo" : daPreset,
    });
  };

  const handleLaunchTrain = () => {
    if (!selectedScript) return;
    onRequestConfirm({
      title: `启动微调脚本：${selectedScript}`,
      description:
        "即将调用本地双卡 RTX 3090 离线微调脚本（方案 A/B 实时 SE(3) 块锚定连乘 + 分位数统计量注入）。",
      checks: [
        gpuBusy
          ? `警告：当前 RTX 3090 正在高负载运行（总显存占用 ${gpuUsed.toFixed(1)} GB），并发启动可能导致 OOM。`
          : `当前双卡显存占用 ${gpuUsed.toFixed(1)} GB，处于空闲可用状态。`,
        "离线保护 HF_HUB_OFFLINE=1 与 TRANSFORMERS_OFFLINE=1 将自动开启。",
        "训练完成后将自动落盘 pretrained_model/ 与 pretrained_model_ema/ 双目录契约元数据。",
      ],
      action: "train_launch_script",
      params: { script_name: selectedScript },
      dangerLabel: "确认启动微调",
    });
  };

  const executeSlash = (raw: string) => {
    const q = raw.trim().toLowerCase();
    if (!q || q === "/dry-run") {
      handleDryRun();
    } else if (q === "/sync-dry" || q.includes("sync")) {
      onStartSafeJob("sync_310_dry_run", {});
    } else if (q === "/pytest-train" || q.includes("pytest") || q.includes("test")) {
      onStartSafeJob("pytest", { module: "train" });
    } else if (q === "/e2e" || q.includes("playback")) {
      onStartSafeJob("e2e_playback", {});
    } else if (q === "/c1-mock" || q.includes("mock") || q.includes("safety")) {
      onStartSafeJob("robot_safety_mock", { steps: 20 });
    } else if (q.includes("dry")) {
      handleDryRun();
    } else {
      onToast(
        "warn",
        `未识别指令 "${raw.trim()}"。支持：/dry-run、/pytest-train、/e2e、/sync-dry、/c1-mock`
      );
      return;
    }
    setCommandInput("");
    setSlashOpen(false);
  };

  const openFrameGallery = (clickedUrl: string) => {
    if (!activeFrame || !clickedUrl) return;
    const targetUrl = artifactUrl(clickedUrl);
    const items: LightboxItem[] = [
      { url: artifactUrl(activeFrame.head), title: `${activeFrame.step} · Head Ego` },
      { url: artifactUrl(activeFrame.left_wrist), title: `${activeFrame.step} · Left Wrist` },
      { url: artifactUrl(activeFrame.right_wrist), title: `${activeFrame.step} · Right Wrist` },
    ].filter((x) => Boolean(x.url));
    const idx = Math.max(0, items.findIndex((x) => x.url === targetUrl));
    if (items.length > 0) onInspectGallery(items, idx);
  };

  const matchedSlash = SLASH_COMMANDS.filter(
    (s) =>
      !commandInput.trim() ||
      s.cmd.includes(commandInput.trim().toLowerCase()) ||
      s.desc.includes(commandInput.trim())
  );
  const safeSlashIdx = Math.min(slashIdx, Math.max(0, matchedSlash.length - 1));

  return (
    <div className="main-pane">
      <div className="main-scroll">
        <div className="view-header">
          <div className="view-title-block">
            <div className="eyebrow">03 / Scheme A·B Fine-Tuning</div>
            <h1 className="serif-title">方案 A/B π0.5 微调</h1>
            <div className="view-subtitle">
              {activeRun && (
                <>
                  <span className={`dot ${activeRun.status === "running" ? "accent pulse" : "sage"}`} />
                  <select
                    className="chip-select mono"
                    style={{ paddingLeft: 4, maxWidth: 260, color: "var(--text-primary)" }}
                    value={activeRun.id}
                    onChange={(e) => onSelectRunId(e.target.value)}
                    aria-label="切换训练实验记录"
                  >
                    {runs.map((r) => (
                      <option key={r.id} value={r.id}>
                        {r.id} ({r.progress_pct}%)
                      </option>
                    ))}
                  </select>
                </>
              )}
              <span>20D 相对位姿 · Chunk 50 · bfloat16</span>
            </div>
          </div>

          <div className="header-actions">
            <button
              className="btn"
              onClick={handleDryRun}
              disabled={!lerobotDatasets.length || busyAction === "train_dry_run"}
            >
              {busyAction === "train_dry_run" ? "预检中…" : "零 GPU 预检"}
            </button>
            <button
              className="btn btn-primary"
              onClick={handleLaunchTrain}
              disabled={!selectedScript || busyAction === "train_launch_script"}
            >
              启动微调
            </button>
          </div>
        </div>

        {/* Sculptural Editorial Telemetry Strip */}
        <div className="metric-strip">
          <div className="metric-cell">
            <span className="metric-label">Step Progress</span>
            <div className="metric-value-row">
              <span className="metric-value">
                {(activeRun?.latest_step ?? 0).toLocaleString()}
              </span>
              <span className="metric-sub mono">
                / {(activeRun?.total_steps ?? 0).toLocaleString()}
              </span>
            </div>
            <div className="progress-hairline">
              <div
                className="progress-hairline-fill"
                style={{ width: `${Math.min(100, activeRun?.progress_pct ?? 0)}%` }}
              />
            </div>
          </div>

          <div className="metric-cell">
            <span className="metric-label">Flow Loss</span>
            <div className="metric-value-row">
              <span className="metric-value">
                {lastLoss !== null && lastLoss !== undefined ? lastLoss.toFixed(4) : "—"}
              </span>
              {lossDropPct && <span className="metric-sub sage mono">{lossDropPct}%</span>}
            </div>
            <span className="metric-sub mono">
              grad {activeRun?.latest_grad_norm?.toFixed(3) ?? "—"}
            </span>
          </div>

          <div className="metric-cell">
            <span className="metric-label">Cadence</span>
            <div className="metric-value-row">
              <span className="metric-value">
                {activeRun?.sec_per_step ? `${activeRun.sec_per_step.toFixed(2)}s` : "—"}
              </span>
              <span className="metric-sub">/ step</span>
            </div>
            <span className="metric-sub mono">
              lr {activeRun?.latest_lr ? activeRun.latest_lr.toExponential(1) : "—"}
            </span>
          </div>

          <div className="metric-cell">
            <span className="metric-label">VRAM · 2×3090</span>
            <div className="metric-value-row">
              <span className="metric-value">{gpuUsed.toFixed(1)}</span>
              <span className="metric-sub mono">
                / {overview.gpus.reduce((s, g) => s + g.memory_total_gb, 0).toFixed(0)} GB
              </span>
            </div>
            <span className="metric-sub mono">
              {overview.gpus.map((g) => `${g.temperature_c}°C`).join(" · ") || "offline"}
            </span>
          </div>
        </div>

        {/* Single Gallery-Grade Surface */}
        <div className="hero-card">
          <div className="hero-card-header">
            <div className="underline-tabs">
              <button
                className={`utab ${heroTab === "curve" ? "active" : ""}`}
                onClick={() => setHeroTab("curve")}
              >
                Loss 曲线
              </button>
              <button
                className={`utab ${heroTab === "pose20d" ? "active" : ""}`}
                onClick={() => setHeroTab("pose20d")}
              >
                20D 分布
              </button>
              <button
                className={`utab ${heroTab === "cameras" ? "active" : ""}`}
                onClick={() => setHeroTab("cameras")}
              >
                三路实拍 ({rolloutsWithFrames.length})
              </button>
              <button
                className={`utab ${heroTab === "checkpoints" ? "active" : ""}`}
                onClick={() => setHeroTab("checkpoints")}
              >
                Checkpoints ({activeRun?.checkpoints.length ?? 0})
              </button>
            </div>
            <span className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
              {daPreset}
            </span>
          </div>

          <div className="hero-card-body">
            {heroTab === "curve" && (
              <div style={{ display: "flex", flexDirection: "column", gap: 22 }}>
                <LossChart
                  points={activeRun?.points || []}
                  activeRunId={activeRun?.id}
                  otherRuns={runs}
                />

                {activeFrame && (
                  <div
                    style={{
                      paddingTop: 18,
                      borderTop: "1px solid var(--border-hairline)",
                    }}
                  >
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        marginBottom: 10,
                      }}
                    >
                      <span className="mono" style={{ fontSize: 10.5, letterSpacing: "0.06em", textTransform: "uppercase", color: "var(--text-muted)" }}>
                        Three-Camera Observation · {activeFrame.step}
                      </span>
                      <button
                        className="btn-ghost"
                        style={{ fontSize: 11.5, padding: "2px 6px" }}
                        onClick={() => setHeroTab("cameras")}
                      >
                        逐帧巡检 →
                      </button>
                    </div>
                    <div className="camera-grid">
                      {[
                        { label: "Head Ego", url: activeFrame.head },
                        { label: "Left Wrist", url: activeFrame.left_wrist },
                        { label: "Right Wrist", url: activeFrame.right_wrist },
                      ].map((cam) => (
                        <div
                          key={cam.label}
                          className="camera-tile"
                          onClick={() => cam.url && openFrameGallery(cam.url)}
                        >
                          {cam.url ? (
                            <img src={artifactUrl(cam.url)} alt={cam.label} />
                          ) : (
                            <div className="empty-box" style={{ height: "100%" }}>无此路图像</div>
                          )}
                          <span className="camera-badge">{cam.label}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}

            {heroTab === "pose20d" && (
              <Pose20DLens
                datasets={overview.datasets}
                selectedPath={selectedDataset}
                onSelectPath={setSelectedDataset}
              />
            )}

            {heroTab === "cameras" && (
              activeRollout && activeFrame ? (
                <div>
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: 10,
                      marginBottom: 16,
                      flexWrap: "wrap",
                    }}
                  >
                    <select
                      className="chip-select mono"
                      style={{ maxWidth: 260 }}
                      value={activeRollout.name}
                      onChange={(e) => {
                        setRolloutName(e.target.value);
                        setFrameIdx(0);
                        setPlaying(false);
                      }}
                    >
                      {rolloutsWithFrames.map((r) => (
                        <option key={r.name} value={r.name}>
                          {r.name} ({r.frame_count}f)
                        </option>
                      ))}
                    </select>

                    <button
                      className="btn"
                      style={{ padding: "4px 10px", fontSize: 12 }}
                      onClick={() => setPlaying((p) => !p)}
                    >
                      {playing ? <Pause size={11} /> : <Play size={11} />}
                      {playing ? "暂停" : "播放"}
                    </button>

                    <button
                      className="icon-btn"
                      disabled={safeFrameIdx === 0}
                      onClick={() => setFrameIdx((i) => Math.max(0, i - 1))}
                    >
                      <ChevronLeft size={15} />
                    </button>
                    <button
                      className="icon-btn"
                      disabled={safeFrameIdx >= activeRollout.frames.length - 1}
                      onClick={() =>
                        setFrameIdx((i) => Math.min(activeRollout.frames.length - 1, i + 1))
                      }
                    >
                      <ChevronRight size={15} />
                    </button>

                    <span className="mono" style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                      {activeFrame.step} ({safeFrameIdx + 1}/{activeRollout.frames.length})
                    </span>

                    <input
                      type="range"
                      className="editorial-range"
                      min={0}
                      max={Math.max(0, activeRollout.frames.length - 1)}
                      value={safeFrameIdx}
                      onChange={(e) => {
                        setPlaying(false);
                        setFrameIdx(Number(e.target.value));
                      }}
                      style={{ flex: 1, minWidth: 120 }}
                      aria-label="Rollout 帧进度"
                    />
                  </div>

                  {activeFrame.telemetry && (
                    <div
                      className="mono"
                      style={{
                        display: "flex",
                        flexWrap: "wrap",
                        gap: 14,
                        fontSize: 11,
                        color: "var(--text-muted)",
                        marginBottom: 12,
                        paddingBottom: 10,
                        borderBottom: "1px solid var(--border-hairline)",
                      }}
                    >
                      <span>seq #{activeFrame.telemetry.frame_seq}</span>
                      {typeof activeFrame.telemetry.rtt_ms === "number" && (
                        <span>RTT {activeFrame.telemetry.rtt_ms.toFixed(1)} ms</span>
                      )}
                      {typeof activeFrame.telemetry.infer_ms === "number" && (
                        <span>infer {activeFrame.telemetry.infer_ms.toFixed(1)} ms</span>
                      )}
                      <span>payload {activeFrame.telemetry.payload_kb.toFixed(1)} KB</span>
                      <span>clamp {activeFrame.telemetry.clipped_steps ?? 0}</span>
                    </div>
                  )}

                  <div className="camera-grid">
                    {[
                      { label: "Head Ego", url: activeFrame.head },
                      { label: "Left Wrist", url: activeFrame.left_wrist },
                      { label: "Right Wrist", url: activeFrame.right_wrist },
                    ].map((cam) => (
                      <div
                        key={cam.label}
                        className="camera-tile"
                        onClick={() => cam.url && openFrameGallery(cam.url)}
                      >
                        {cam.url ? (
                          <img src={artifactUrl(cam.url)} alt={cam.label} />
                        ) : (
                          <div className="empty-box" style={{ height: "100%" }}>无图像</div>
                        )}
                        <span className="camera-badge">{cam.label}</span>
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="empty-box">暂无 Rollout 留存帧记录</div>
              )
            )}

            {heroTab === "checkpoints" && (
              <table className="clean-table">
                <thead>
                  <tr>
                    <th>Step</th>
                    <th>Weights</th>
                    <th>EMA</th>
                    <th>Contract</th>
                    <th>State Format</th>
                    <th style={{ textAlign: "right" }}>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {(activeRun?.checkpoints || []).length === 0 ? (
                    <tr>
                      <td colSpan={6} style={{ color: "var(--text-muted)", textAlign: "center", padding: 24 }}>
                        该实验目录暂未落盘 checkpoint
                      </td>
                    </tr>
                  ) : (
                    activeRun?.checkpoints.map((c) => (
                      <tr key={c.name}>
                        <td className="mono">{c.name}</td>
                        <td className="mono">{c.has_pretrained ? "Ready" : "—"}</td>
                        <td className="mono">{c.has_ema ? "EMA" : "—"}</td>
                        <td>
                          <span className={`meta-chip ${c.has_deploy_meta ? "sage" : "amber"}`}>
                            {c.has_deploy_meta ? "Verified" : "Missing"}
                          </span>
                        </td>
                        <td className="mono" style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
                          {c.state_format?.replace(/^canonical_/, "") || "—"}
                        </td>
                        <td style={{ textAlign: "right", whiteSpace: "nowrap" }}>
                          <button
                            className="btn-ghost"
                            style={{ padding: "3px 8px", fontSize: 11.5 }}
                            onClick={async () => {
                              const ok = await copyToClipboard(c.path);
                              onToast(ok ? "success" : "error", ok ? `已复制路径：${c.name}` : "复制失败");
                            }}
                          >
                            <Copy size={11} /> 路径
                          </button>
                          <button
                            className="btn-ghost"
                            style={{ padding: "3px 8px", fontSize: 11.5, color: "var(--accent)", fontWeight: 500 }}
                            onClick={() => onDeployCheckpoint(c.path)}
                          >
                            部署 <ArrowRight size={11} />
                          </button>
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            )}
          </div>
        </div>

        <ExecutionStream
          viewId="training"
          jobs={jobs}
          expandedJobId={expandedJobId}
          focusSeq={focusSeq}
          onSelectJob={onSelectJob}
          onCancelJob={onCancelJob}
          onDeleteJob={onDeleteJob}
          onClearFinished={onClearFinished}
          onToast={onToast}
          staticLogTitle={activeRun ? `训练日志 · ${activeRun.id}` : undefined}
          staticLogSubtitle={activeRun?.log_file}
          staticLogLines={activeRun?.tail_lines}
          staticLogRunning={activeRun?.status === "running"}
        />
      </div>

      {/* Centered 760px Claude Desktop Floating Prompt Pill */}
      <div className="composer-dock">
        <div className="composer-box" style={{ position: "relative" }}>
          {slashOpen && matchedSlash.length > 0 && (
            <div className="slash-popover">
              {matchedSlash.map((item, idx) => (
                <button
                  key={item.cmd}
                  className="slash-item"
                  style={
                    idx === safeSlashIdx
                      ? { background: "var(--bg-hover-tint)" }
                      : undefined
                  }
                  onMouseEnter={() => setSlashIdx(idx)}
                  onMouseDown={(e) => {
                    e.preventDefault();
                    executeSlash(item.cmd);
                  }}
                >
                  <span className="mono" style={{ fontWeight: 600, color: "var(--accent)" }}>
                    {item.cmd}
                  </span>
                  <span style={{ color: "var(--text-secondary)", fontSize: 12 }}>{item.desc}</span>
                </button>
              ))}
            </div>
          )}

          <input
            className="composer-input"
            value={commandInput}
            onFocus={() => {
              setSlashIdx(0);
              setSlashOpen(commandInput.startsWith("/") || commandInput === "");
            }}
            onBlur={() => window.setTimeout(() => setSlashOpen(false), 150)}
            onChange={(e) => {
              setCommandInput(e.target.value);
              setSlashIdx(0);
              setSlashOpen(e.target.value.startsWith("/") || e.target.value === "");
            }}
            onKeyDown={(e) => {
              if (slashOpen && matchedSlash.length > 0) {
                if (e.key === "ArrowDown") {
                  e.preventDefault();
                  setSlashIdx((i) => (i + 1) % matchedSlash.length);
                  return;
                }
                if (e.key === "ArrowUp") {
                  e.preventDefault();
                  setSlashIdx((i) => (i - 1 + matchedSlash.length) % matchedSlash.length);
                  return;
                }
                if (e.key === "Tab") {
                  e.preventDefault();
                  setCommandInput(matchedSlash[safeSlashIdx].cmd);
                  return;
                }
              }
              if (e.key === "Enter" && !e.nativeEvent.isComposing && e.keyCode !== 229) {
                e.preventDefault();
                if (slashOpen && matchedSlash.length > 0) {
                  executeSlash(matchedSlash[safeSlashIdx].cmd);
                } else {
                  executeSlash(commandInput);
                }
              } else if (e.key === "Escape") {
                setSlashOpen(false);
              }
            }}
            placeholder="输入 / 呼出快捷命令（↑↓ 选择，Tab 补全，Enter 执行）…"
          />
          <div className="composer-bar">
            <div className="composer-chips">
              <select
                className="chip-select"
                value={selectedDataset}
                onChange={(e) => setSelectedDataset(e.target.value)}
                title="预检数据集"
              >
                {lerobotDatasets.map((d) => (
                  <option key={d.path} value={d.path}>
                    {shortDsName(d.name)}
                  </option>
                ))}
              </select>
              <select
                className="chip-select"
                value={daPreset}
                onChange={(e) => setDaPreset(e.target.value)}
                title="域适应预设"
              >
                <option value="v3_virtual_cam">v3_virtual_cam</option>
                <option value="v2_vis_servo">v2_vis_servo</option>
                <option value="v1">v1</option>
                <option value="off">no_adapt</option>
              </select>
              <select
                className="chip-select mono"
                value={selectedScript}
                onChange={(e) => setSelectedScript(e.target.value)}
                title="训练脚本"
              >
                {overview.training.scripts.map((s) => (
                  <option key={s.name} value={s.name}>
                    {s.name.replace(/\.sh$/, "")}
                  </option>
                ))}
              </select>
            </div>
            <button
              className="composer-send"
              onClick={() => executeSlash(commandInput)}
              title="执行指令"
            >
              <ArrowUp size={14} strokeWidth={2.4} />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

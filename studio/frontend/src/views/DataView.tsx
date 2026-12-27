import { ArrowUp, Copy } from "lucide-react";
import { useEffect, useState } from "react";
import { copyToClipboard } from "../api/client";
import { ExecutionStream } from "../components/ExecutionStream";
import { Pose20DLens } from "../components/Pose20DLens";
import type { ConfirmRequest, JobSummary, OverviewPayload } from "../types";

interface Props {
  overview: OverviewPayload;
  jobs: JobSummary[];
  expandedJobId: string | null;
  focusSeq: number;
  onSelectJob: (id: string | null) => void;
  onCancelJob: (id: string) => void;
  onDeleteJob: (id: string) => void;
  onClearFinished: () => void;
  onStartSafeJob: (action: string, params?: Record<string, unknown>) => void;
  onRequestConfirm: (req: ConfirmRequest) => void;
  onToast: (kind: "info" | "success" | "warn" | "error", msg: string) => void;
}

export function DataView({
  overview,
  jobs,
  expandedJobId,
  focusSeq,
  onSelectJob,
  onCancelJob,
  onDeleteJob,
  onClearFinished,
  onStartSafeJob,
  onRequestConfirm,
  onToast,
}: Props) {
  const datasets = overview.datasets;
  const lerobot = datasets.filter((d) => d.kind === "lerobot_pi05");
  const rawDirs = datasets.filter((d) => d.kind === "raw_pika");
  const stage1 = overview.verification.stages.find((s) => s.id === "stage_1");
  const stage1Report = (stage1?.report || {}) as Record<string, any>;

  const [selectedPath, setSelectedPath] = useState<string>(datasets[0]?.path || "");
  const [selectedEpisode, setSelectedEpisode] = useState<string>("");
  const [stripDstName, setStripDstName] = useState<string>("");
  const [videoMode, setVideoMode] = useState<"copy" | "hardlink">("copy");

  const activeDs = datasets.find((d) => d.path === selectedPath) || datasets[0] || null;

  useEffect(() => {
    setSelectedEpisode("");
    if (activeDs) {
      setStripDstName(`${activeDs.name}_umi_stripped`);
    }
  }, [activeDs?.path]);

  const filterTarget =
    activeDs && activeDs.kind === "raw_pika" && selectedEpisode
      ? `${activeDs.path}/${selectedEpisode}`
      : activeDs?.path || "";

  const handleStrip = () => {
    if (!activeDs || activeDs.kind !== "lerobot_pi05") {
      onToast("warn", "请先选中一个 umi_ego LeRobot 数据集");
      return;
    }
    const parent = activeDs.path.slice(0, activeDs.path.lastIndexOf("/"));
    const stripped = stripDstName.replace(/[/\\]/g, "").trim();
    const cleanName = stripped || `${activeDs.name}_umi_stripped`;
    const dst = `${parent}/${cleanName}`;
    onRequestConfirm({
      title: "三路 umi_ego → 纯双腕 umi 无损剥离",
      description: `将对 ${activeDs.name} 执行代数消元并输出至 ${dst}，同时重算 50 步块锚定统计量并校验双爪 SE(3) 闭合不变式。`,
      checks: [
        `源数据集：${activeDs.path}`,
        `输出目录：${dst}`,
        `视频模式：${videoMode}（零重编码）+ 自动运行 --verify 独立验收`,
      ],
      action: "umi_strip",
      params: { src: activeDs.path, dst, video_mode: videoMode },
      dangerLabel: "确认剥离写入",
    });
  };

  return (
    <div className="main-pane">
      <div className="main-scroll">
        <div className="view-header">
          <div className="view-title-block">
            <div className="eyebrow">01 / Data Pipeline &amp; Alignment</div>
            <h1 className="serif-title">数据清洗与切段</h1>
            <div className="view-subtitle">
              <span>int64 纳秒对齐 · SO(3) 跳变审计 · LeRobot v3.0 · 双爪代数消元</span>
            </div>
          </div>
          <div className="header-actions">
            {activeDs?.kind === "lerobot_pi05" ? (
              <button
                className="btn"
                onClick={() => onStartSafeJob("train_dry_run", { dataset_root: activeDs.path })}
              >
                零 GPU 预检此集
              </button>
            ) : (
              <button
                className="btn"
                onClick={() => filterTarget && onStartSafeJob("raw_sync_filter", { target_path: filterTarget })}
                disabled={!filterTarget}
              >
                运行同步体检
              </button>
            )}
            <button
              className="btn btn-primary"
              onClick={handleStrip}
              disabled={!activeDs || activeDs.kind !== "lerobot_pi05" || activeDs.mode === "umi"}
            >
              剥离为纯 UMI
            </button>
          </div>
        </div>

        <div className="metric-strip">
          <div className="metric-cell">
            <span className="metric-label">Total Datasets</span>
            <div className="metric-value-row">
              <span className="metric-value">{datasets.length}</span>
              <span className="metric-sub">local</span>
            </div>
          </div>
          <div className="metric-cell">
            <span className="metric-label">LeRobot π0.5</span>
            <div className="metric-value-row">
              <span className="metric-value">{lerobot.length}</span>
              <span className="metric-sub sage">
                {lerobot.filter((d) => d.has_chunk_stats).length} verified
              </span>
            </div>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Raw Pika</span>
            <div className="metric-value-row">
              <span className="metric-value">{rawDirs.length}</span>
              <span className="metric-sub">captures</span>
            </div>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Stage 1 Retention</span>
            <div className="metric-value-row">
              <span className="metric-value">
                {stage1Report.kept_ratio != null
                  ? `${(Number(stage1Report.kept_ratio) * 100).toFixed(1)}%`
                  : "—"}
              </span>
              <span className="metric-sub">
                {Array.isArray(stage1Report.kept_segments)
                  ? stage1Report.kept_segments.length
                  : (stage1Report.n_kept_segments ?? "—")}{" "}
                segs
              </span>
            </div>
          </div>
        </div>

        <div className="hero-card">
          <div className="hero-card-header">
            <span className="mono" style={{ fontSize: 11, letterSpacing: "0.06em", textTransform: "uppercase", color: "var(--text-muted)" }}>
              Dataset Inventory · /home/shawn/pika_datasets
            </span>
            <button
              className="btn-ghost"
              style={{ fontSize: 12, padding: "4px 8px" }}
              onClick={() => onStartSafeJob("pytest", { module: "data_pipeline" })}
            >
              data_pipeline 单测 →
            </button>
          </div>
          <div className="hero-card-body" style={{ padding: "12px 24px 22px" }}>
            <table className="clean-table">
              <thead>
                <tr>
                  <th>Dataset</th>
                  <th>Modality</th>
                  <th>Volume</th>
                  <th>Chunk Stats</th>
                  <th>Contract</th>
                </tr>
              </thead>
              <tbody>
                {datasets.map((d) => {
                  const selected = activeDs?.path === d.path;
                  return (
                    <tr
                      key={d.path}
                      className={selected ? "row-selected" : ""}
                      style={{ cursor: "pointer" }}
                      onClick={() => setSelectedPath(d.path)}
                    >
                      <td className="mono" style={{ fontWeight: selected ? 600 : 400 }}>
                        {d.name}
                      </td>
                      <td className="mono" style={{ color: "var(--text-secondary)" }}>
                        {d.kind === "lerobot_pi05" ? d.mode : "raw"}
                      </td>
                      <td className="mono" style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                        {d.episodes ?? "—"} ep {d.frames ? `· ${d.frames.toLocaleString()}f` : ""}
                      </td>
                      <td>
                        {d.kind === "lerobot_pi05" ? (
                          <span className={`meta-chip ${d.has_chunk_stats ? "sage" : "amber"}`}>
                            {d.has_chunk_stats ? "Verified" : "Missing"}
                          </span>
                        ) : (
                          <span style={{ color: "var(--text-muted)" }}>—</span>
                        )}
                      </td>
                      <td className="mono" style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
                        {d.state_format?.replace(/^canonical_/, "") || "—"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>

            {activeDs && (
              <div className="sub-panel" style={{ marginTop: 18 }}>
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10 }}>
                  <span className="mono" style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                    {activeDs.path}
                  </span>
                  <button
                    className="btn-ghost"
                    style={{ fontSize: 11.5, padding: "2px 8px" }}
                    onClick={async () => {
                      const ok = await copyToClipboard(activeDs.path);
                      onToast(ok ? "success" : "error", ok ? "已复制数据集路径" : "复制失败");
                    }}
                  >
                    <Copy size={11} /> 复制路径
                  </button>
                </div>

                {activeDs.kind === "raw_pika" && activeDs.episode_dirs && activeDs.episode_dirs.length > 0 && (
                  <div style={{ display: "flex", alignItems: "center", gap: 4, flexWrap: "wrap", marginTop: 10 }}>
                    <button
                      className={`mini-pill ${selectedEpisode === "" ? "active" : ""}`}
                      onClick={() => setSelectedEpisode("")}
                    >
                      All Episodes
                    </button>
                    {activeDs.episode_dirs.slice(0, 10).map((ep) => (
                      <button
                        key={ep}
                        className={`mini-pill mono ${selectedEpisode === ep ? "active" : ""}`}
                        onClick={() => setSelectedEpisode(ep)}
                      >
                        {ep}
                      </button>
                    ))}
                  </div>
                )}

                {activeDs.kind === "lerobot_pi05" && activeDs.has_chunk_stats && (
                  <div style={{ marginTop: 14, paddingTop: 14, borderTop: "1px solid var(--border-hairline)" }}>
                    <Pose20DLens datasets={datasets} selectedPath={activeDs.path} />
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        <ExecutionStream
          viewId="data"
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

      <div className="composer-dock">
        <div className="composer-box">
          <div className="composer-bar">
            <div className="composer-chips" style={{ flex: 1, gap: 10 }}>
              <span className="mono" style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                {activeDs ? `${activeDs.name}${selectedEpisode ? `/${selectedEpisode}` : ""}` : "未选择"}
              </span>
              {activeDs?.kind === "lerobot_pi05" && activeDs.mode !== "umi" && (
                <>
                  <input
                    className="chip-input mono"
                    style={{ width: 210 }}
                    value={stripDstName}
                    onChange={(e) => setStripDstName(e.target.value)}
                    placeholder="输出 UMI 目录名"
                  />
                  <select
                    className="chip-select mono"
                    value={videoMode}
                    onChange={(e) => setVideoMode(e.target.value as "copy" | "hardlink")}
                  >
                    <option value="copy">copy</option>
                    <option value="hardlink">hardlink</option>
                  </select>
                </>
              )}
            </div>
            <button
              className="composer-send"
              onClick={() => {
                if (activeDs?.kind === "lerobot_pi05" && activeDs.mode !== "umi") {
                  handleStrip();
                } else if (activeDs?.kind === "lerobot_pi05") {
                  onStartSafeJob("train_dry_run", { dataset_root: activeDs.path });
                } else if (filterTarget) {
                  onStartSafeJob("raw_sync_filter", { target_path: filterTarget });
                }
              }}
              title="执行操作"
            >
              <ArrowUp size={14} strokeWidth={2.4} />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

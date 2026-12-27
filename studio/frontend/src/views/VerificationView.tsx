import { Copy } from "lucide-react";
import { useMemo, useState } from "react";
import { artifactUrl, copyToClipboard } from "../api/client";
import { ExecutionStream } from "../components/ExecutionStream";
import type { JobSummary, LightboxItem, OverviewPayload } from "../types";

interface Props {
  overview: OverviewPayload;
  selectedStageId: string;
  onSelectStageId: (id: string) => void;
  jobs: JobSummary[];
  expandedJobId: string | null;
  focusSeq: number;
  onSelectJob: (id: string | null) => void;
  onCancelJob: (id: string) => void;
  onDeleteJob: (id: string) => void;
  onClearFinished: () => void;
  onStartSafeJob: (action: string, params?: Record<string, unknown>) => void;
  onInspectGallery: (items: LightboxItem[], index: number) => void;
  onToast: (kind: "info" | "success" | "warn" | "error", msg: string) => void;
}

function matchStageMedia(stageId: string, mediaName: string, mediaStage: string): boolean {
  if (stageId === "e2e") return mediaStage === "e2e";
  if (stageId === "stage_2_1") return mediaName.includes("2_1");
  if (stageId === "stage_2_2") return mediaName.includes("2_2");
  if (stageId === "stage_2_3") return mediaName.includes("2_3");
  return mediaStage === stageId;
}

export function VerificationView({
  overview,
  selectedStageId,
  onSelectStageId,
  jobs,
  expandedJobId,
  focusSeq,
  onSelectJob,
  onCancelJob,
  onDeleteJob,
  onClearFinished,
  onStartSafeJob,
  onInspectGallery,
  onToast,
}: Props) {
  const stages = overview.verification.stages;
  const [pytestModule, setPytestModule] = useState<string>("all");
  const [showRawJson, setShowRawJson] = useState(false);

  const activeStage = stages.find((s) => s.id === selectedStageId) || stages[stages.length - 1] || stages[0];
  const passedCount = stages.filter((s) => s.status === "PASS").length;
  const e2eReport = (stages.find((s) => s.id === "e2e")?.report || {}) as Record<string, any>;

  const stageMedia = useMemo(() => {
    if (!activeStage) return [];
    const matched = overview.verification.media.filter((m) =>
      matchStageMedia(activeStage.id, m.name, m.stage)
    );
    return matched.length > 0 ? matched : overview.verification.media.filter((m) => m.stage === "e2e");
  }, [activeStage, overview.verification.media]);

  const galleryItems: LightboxItem[] = stageMedia.map((m) => ({
    url: artifactUrl(m.url),
    title: `${m.stage} / ${m.name}`,
    relPath: m.rel_path,
  }));

  const stageMetrics = useMemo(() => {
    if (!activeStage?.report) return [];
    const entries: { k: string; v: string }[] = [];
    for (const [k, v] of Object.entries(activeStage.report)) {
      if (v === null || v === undefined) continue;
      if (typeof v === "string" || typeof v === "number" || typeof v === "boolean") {
        entries.push({ k, v: String(v) });
      }
      if (entries.length >= 8) break;
    }
    return entries;
  }, [activeStage]);

  return (
    <div className="main-pane">
      <div className="main-scroll">
        <div className="view-header">
          <div className="view-title-block">
            <div className="eyebrow">04 / Offline Gates &amp; 7-DOF Simulation</div>
            <h1 className="serif-title">Stage 1–5 离线门禁与闭环仿真</h1>
            <div className="view-subtitle">
              <span>10 个业务包零反向依赖 · 7-DOF URDF 闭环 · Rerun 3D 归档</span>
            </div>
          </div>
          <div className="header-actions">
            <button className="btn" onClick={() => onStartSafeJob("robot_safety_mock", { steps: 20 })}>
              C1 安全 Mock
            </button>
            <button className="btn btn-primary" onClick={() => onStartSafeJob("e2e_playback")}>
              Stage 1→5 回放
            </button>
          </div>
        </div>

        <div className="metric-strip">
          <div className="metric-cell">
            <span className="metric-label">Gates Passed</span>
            <div className="metric-value-row">
              <span className="metric-value">
                {passedCount} / {stages.length}
              </span>
            </div>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Chunk Chain Error</span>
            <div className="metric-value-row">
              <span className="metric-value">
                {e2eReport.stage_3_action_chunks?.chunk_composition_max_pos_err_mm ?? 0}
              </span>
              <span className="metric-sub">mm</span>
            </div>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Initial FK Error</span>
            <div className="metric-value-row">
              <span className="metric-value">
                {e2eReport.stage_4_head_camera_and_state_loop?.init_pose_live_fk_max_err_mm ?? 0}
              </span>
              <span className="metric-sub">mm</span>
            </div>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Rerun Archives</span>
            <div className="metric-value-row">
              <span className="metric-value">{overview.verification.rrds.length}</span>
              <span className="metric-sub">.rrd</span>
            </div>
          </div>
        </div>

        <div className="hero-card">
          <div className="hero-card-header">
            <span className="mono" style={{ fontSize: 11, letterSpacing: "0.06em", textTransform: "uppercase", color: "var(--text-muted)" }}>
              Audit Reports &amp; Visual Proofs
            </span>
            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <select
                className="chip-select mono"
                value={pytestModule}
                onChange={(e) => setPytestModule(e.target.value)}
              >
                <option value="all">all suites</option>
                {overview.test_modules.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
              <button
                className="btn-ghost"
                style={{ padding: "4px 8px", fontSize: 12, color: "var(--accent)", fontWeight: 500 }}
                onClick={() => onStartSafeJob("pytest", { module: pytestModule })}
              >
                运行 pytest →
              </button>
            </div>
          </div>
          <div className="hero-card-body">
            <div className="two-col-grid">
              <div>
                <table className="clean-table">
                  <thead>
                    <tr>
                      <th>Stage</th>
                      <th>Verdict</th>
                      <th style={{ textAlign: "right" }}>Run</th>
                    </tr>
                  </thead>
                  <tbody>
                    {stages.map((s) => {
                      const isSel = s.id === activeStage?.id;
                      return (
                        <tr
                          key={s.id}
                          className={isSel ? "row-selected" : ""}
                          style={{ cursor: "pointer" }}
                          onClick={() => onSelectStageId(s.id)}
                        >
                          <td style={{ fontWeight: isSel ? 600 : 400 }}>{s.title}</td>
                          <td>
                            <span className={`meta-chip ${s.status === "PASS" ? "sage" : "amber"}`}>
                              {s.status}
                            </span>
                          </td>
                          <td style={{ textAlign: "right" }}>
                            {["stage_2_1", "stage_2_2", "stage_2_3", "stage_3", "stage_4"].includes(s.id) && (
                              <button
                                className="btn-ghost"
                                style={{ padding: "2px 8px", fontSize: 11.5 }}
                                onClick={(e) => {
                                  e.stopPropagation();
                                  onStartSafeJob("stage_audit", { stage: s.id });
                                }}
                              >
                                重跑
                              </button>
                            )}
                            {s.id === "stage_5" && (
                              <button
                                className="btn-ghost"
                                style={{ padding: "2px 8px", fontSize: 11.5 }}
                                onClick={(e) => {
                                  e.stopPropagation();
                                  onStartSafeJob("robot_safety_mock", { steps: 20 });
                                }}
                              >
                                Mock
                              </button>
                            )}
                            {s.id === "e2e" && (
                              <button
                                className="btn-ghost"
                                style={{ padding: "2px 8px", fontSize: 11.5 }}
                                onClick={(e) => {
                                  e.stopPropagation();
                                  onStartSafeJob("e2e_playback");
                                }}
                              >
                                回放
                              </button>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
                {stageMedia.length > 0 && (
                  <div
                    style={{
                      display: "grid",
                      gridTemplateColumns: stageMedia.length > 1 ? "1fr 1fr" : "1fr",
                      gap: 10,
                    }}
                  >
                    {stageMedia.slice(0, 4).map((m, idx) => (
                      <div
                        key={m.rel_path}
                        className="proof-card"
                        onClick={() => onInspectGallery(galleryItems, idx)}
                      >
                        <img
                          src={artifactUrl(m.url)}
                          alt={m.name}
                          style={{
                            height: stageMedia.length === 1 ? 184 : 114,
                            objectFit: m.ext === ".svg" ? "contain" : "cover",
                            padding: m.ext === ".svg" ? 8 : 0,
                          }}
                        />
                        <div className="proof-caption">
                          <span className="mono" style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                            {m.name}
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                {activeStage && (
                  <div className="insp-card">
                    <div className="insp-heading">
                      <span>{activeStage.title}</span>
                      <button
                        className="btn-ghost"
                        style={{ padding: "2px 6px", fontSize: 11, textTransform: "none" }}
                        onClick={() => setShowRawJson((v) => !v)}
                      >
                        {showRawJson ? "Summary" : "Raw JSON"}
                      </button>
                    </div>
                    {showRawJson ? (
                      <pre className="terminal-box" style={{ margin: 0, maxHeight: 190 }}>
                        {JSON.stringify(activeStage.report, null, 2)}
                      </pre>
                    ) : (
                      <div className="kv-list">
                        {(activeStage.summary.length > 0 ? activeStage.summary : stageMetrics).map((pair) => (
                          <div className="kv-row" key={pair.k}>
                            <span className="kv-key mono">{pair.k}</span>
                            <span className="kv-val">{pair.v}</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>

            {overview.verification.rrds.length > 0 && (
              <div style={{ marginTop: 20, paddingTop: 16, borderTop: "1px solid var(--border-hairline)" }}>
                <div className="insp-heading">
                  <span>Rerun .rrd Recordings (Click to copy command)</span>
                </div>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                  {overview.verification.rrds.slice(0, 10).map((r) => (
                    <button
                      key={r.rel_path}
                      className="mini-pill mono"
                      style={{ border: "1px solid var(--border-hairline)", padding: "4px 9px" }}
                      onClick={async () => {
                        const cmd = `rerun "${r.rel_path}"`;
                        const ok = await copyToClipboard(cmd);
                        onToast(ok ? "success" : "error", ok ? `已复制：${cmd}` : "复制失败");
                      }}
                    >
                      {r.name} ({r.size_mb}M) <Copy size={10} style={{ marginLeft: 4, verticalAlign: -1 }} />
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>

        <ExecutionStream
          viewId="verification"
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

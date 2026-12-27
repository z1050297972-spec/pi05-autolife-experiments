import { Copy } from "lucide-react";
import { useState } from "react";
import { artifactUrl, copyToClipboard } from "../api/client";
import type { LightboxItem, NavView, OverviewPayload } from "../types";

interface Props {
  overview: OverviewPayload;
  onNavigate: (view: NavView) => void;
  onSelectStage: (stageId: string) => void;
  onInspectGallery: (items: LightboxItem[], index: number) => void;
  onRunSyncDryRun: () => void;
  onToast: (kind: "info" | "success" | "warn" | "error", msg: string) => void;
}

type InspectorTab = "contract" | "robot" | "artifacts";

export function RightInspector({
  overview,
  onNavigate,
  onSelectStage,
  onInspectGallery,
  onRunSyncDryRun,
  onToast,
}: Props) {
  const [tab, setTab] = useState<InspectorTab>("contract");
  const robotCfg = overview.configs.robot.data || {};
  const wsCfg = overview.configs.workstation.data || {};
  const embCfg = overview.configs.embodiment.data || {};
  const rollout = robotCfg.rollout || {};
  const safety = robotCfg.safety || {};
  const conn = robotCfg.connection || {};
  const activePresets = embCfg.active_presets || {};

  const mediaGallery: LightboxItem[] = overview.verification.media.map((m) => ({
    url: artifactUrl(m.url),
    title: `${m.stage} / ${m.name}`,
    relPath: m.rel_path,
  }));

  const handleCopyRerun = async (relPath: string) => {
    const cmd = `rerun "${relPath}"`;
    const ok = await copyToClipboard(cmd);
    onToast(ok ? "success" : "error", ok ? `已复制：${cmd}` : "复制失败");
  };

  return (
    <aside className="inspector">
      <div className="inspector-tabs">
        <button
          className={`utab ${tab === "contract" ? "active" : ""}`}
          onClick={() => setTab("contract")}
        >
          契约
        </button>
        <button
          className={`utab ${tab === "robot" ? "active" : ""}`}
          onClick={() => setTab("robot")}
        >
          310 真机
        </button>
        <button
          className={`utab ${tab === "artifacts" ? "active" : ""}`}
          onClick={() => setTab("artifacts")}
        >
          产物
        </button>
      </div>

      <div className="inspector-scroll">
        {tab === "contract" && (
          <>
            <div className="insp-card">
              <div className="insp-heading">
                <span>AutoLife 310 · C1/C2</span>
                <span className="mono" style={{ textTransform: "none" }}>
                  {rollout.mode || "dry_run"}
                </span>
              </div>
              <div className="kv-list">
                <div className="kv-row">
                  <span className="kv-key">控制节拍</span>
                  <span className="kv-val">
                    {rollout.hz ?? 10} Hz · k={rollout.k_exec ?? 10}
                  </span>
                </div>
                <div className="kv-row">
                  <span className="kv-key">桌面高度</span>
                  <span className="kv-val">{safety.table_height_m ?? 0.76} m</span>
                </div>
                <div className="kv-row">
                  <span className="kv-key">头摄外参</span>
                  <span className="kv-val">
                    {rollout.head_extrinsic_preset || activePresets.autolife_real_extrinsic_preset || "live_ba"}
                  </span>
                </div>
                <div className="kv-row">
                  <span className="kv-key">同步边界</span>
                  <span className="kv-val">9 modules</span>
                </div>
              </div>
            </div>

            <div className="insp-card">
              <div className="insp-heading">
                <span>20D Contract</span>
              </div>
              <div className="kv-list">
                <div className="kv-row">
                  <span className="kv-key">state_format</span>
                  <span className="kv-val">
                    {String(rollout.state_format || "canonical_inter_hand_e_star_20d").replace("canonical_", "")}
                  </span>
                </div>
                <div className="kv-row">
                  <span className="kv-key">gripper_ref</span>
                  <span className="kv-val">{rollout.gripper_reference || "pad_bbox_center"}</span>
                </div>
                <div className="kv-row">
                  <span className="kv-key">denoise_steps</span>
                  <span className="kv-val">{wsCfg.model?.num_inference_steps ?? 10}</span>
                </div>
                <div className="kv-row">
                  <span className="kv-key">strict_init_ood</span>
                  <span className="kv-val">{String(safety.strict_init_state ?? true)}</span>
                </div>
                <div className="kv-row">
                  <span className="kv-key">real_stage5</span>
                  <span className="kv-val">{String(safety.require_real_stage5 ?? true)}</span>
                </div>
              </div>
            </div>

            <div className="insp-card">
              <div className="insp-heading">
                <span>Stage Gates</span>
                <button
                  className="btn-ghost"
                  style={{ padding: "1px 5px", fontSize: 11, textTransform: "none" }}
                  onClick={() => onNavigate("verification")}
                >
                  查看全部
                </button>
              </div>
              <div className="stepper">
                {overview.verification.stages
                  .filter((s) => s.id !== "stage_1")
                  .map((stage) => {
                    const ok = stage.status === "PASS";
                    return (
                      <button
                        key={stage.id}
                        className="stepper-item"
                        onClick={() => onSelectStage(stage.id)}
                      >
                        <span className="stepper-node">
                          <span className={`dot ${ok ? "sage" : "amber"}`} />
                        </span>
                        <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                          {stage.title}
                        </span>
                      </button>
                    );
                  })}
              </div>
            </div>
          </>
        )}

        {tab === "robot" && (
          <>
            <div className="insp-card">
              <div className="insp-heading">
                <span>C1 Safety Envelope</span>
              </div>
              <div className="kv-list">
                <div className="kv-row">
                  <span className="kv-key">单步限幅</span>
                  <span className="kv-val">
                    {((safety.max_step_m ?? 0.015) * 1000).toFixed(0)}mm / {safety.max_rot_deg ?? 5}°
                  </span>
                </div>
                <div className="kv-row">
                  <span className="kv-key">ws_min_m</span>
                  <span className="kv-val">{JSON.stringify(safety.ws_min_m || [])}</span>
                </div>
                <div className="kv-row">
                  <span className="kv-key">ws_max_m</span>
                  <span className="kv-val">{JSON.stringify(safety.ws_max_m || [])}</span>
                </div>
                <div className="kv-row">
                  <span className="kv-key">堵转熔断</span>
                  <span className="kv-val">
                    {((safety.tracking_stall_pos_err_m ?? 0.035) * 1000).toFixed(0)}mm × {safety.max_consecutive_tracking_stall ?? 15}
                  </span>
                </div>
                <div className="kv-row">
                  <span className="kv-key">传输编码</span>
                  <span className="kv-val">{conn.image_encoding || "raw_rgb224"}</span>
                </div>
              </div>
            </div>

            {overview.autolife_snapshot && (
              <div className="insp-card">
                <div className="insp-heading">
                  <span>Live Snapshot · {overview.autolife_snapshot.node_id}</span>
                </div>
                <div className="kv-list">
                  <div className="kv-row">
                    <span className="kv-key">双腕间距</span>
                    <span className="kv-val">
                      {overview.autolife_snapshot.bimanual_wrist_sep_mm.toFixed(1)} mm
                    </span>
                  </div>
                  <div className="kv-row">
                    <span className="kv-key">桌面净空 (L / R)</span>
                    <span className="kv-val">
                      {(() => {
                        const tZ = safety.table_height_m ?? 0.76;
                        const lMm = Math.round((overview.autolife_snapshot.left_pos_m[2] - tZ) * 1000);
                        const rMm = Math.round((overview.autolife_snapshot.right_pos_m[2] - tZ) * 1000);
                        const fmt = (n: number) => (n >= 0 ? `+${n}` : `${n}`);
                        return `${fmt(lMm)} / ${fmt(rMm)} mm`;
                      })()}
                    </span>
                  </div>
                  {overview.autolife_snapshot.sync_delta_ms != null && (
                    <div className="kv-row">
                      <span className="kv-key">EEF↔Joints 同步差</span>
                      <span className="kv-val">{overview.autolife_snapshot.sync_delta_ms.toFixed(3)} ms</span>
                    </div>
                  )}
                </div>
              </div>
            )}

            <div className="insp-card">
              <div className="insp-heading">
                <span>Onboard Sync</span>
              </div>
              <p style={{ fontSize: 12, color: "var(--text-secondary)", margin: "0 0 12px", lineHeight: 1.6 }}>
                仅同步白名单内的机载模块，保留机载 <code className="mono">rollouts/</code> 目录。
              </p>
              <button className="btn" style={{ width: "100%", justifyContent: "center" }} onClick={onRunSyncDryRun}>
                预演 sync_to_310 --dry-run
              </button>
            </div>
          </>
        )}

        {tab === "artifacts" && (
          <>
            <div className="insp-card">
              <div className="insp-heading">
                <span>Proof Figures ({overview.verification.media.length})</span>
              </div>
              <div className="sidebar-list">
                {overview.verification.media.map((m, idx) => (
                  <button
                    key={m.rel_path}
                    className="session-item"
                    onClick={() => onInspectGallery(mediaGallery, idx)}
                  >
                    <span className="session-item-name mono" style={{ fontSize: 11 }}>
                      {m.name}
                    </span>
                    <span className="mono" style={{ fontSize: 10, color: "var(--text-muted)" }}>
                      {m.stage}
                    </span>
                  </button>
                ))}
              </div>
            </div>

            <div className="insp-card">
              <div className="insp-heading">
                <span>Rerun .rrd ({overview.verification.rrds.length})</span>
              </div>
              <div className="sidebar-list">
                {overview.verification.rrds.slice(0, 10).map((r) => (
                  <button
                    key={r.rel_path}
                    className="session-item"
                    onClick={() => void handleCopyRerun(r.rel_path)}
                    title={`点击复制 rerun "${r.rel_path}"`}
                  >
                    <span className="session-item-name mono" style={{ fontSize: 11 }}>
                      {r.name}
                    </span>
                    <span className="mono" style={{ fontSize: 10, color: "var(--text-muted)" }}>
                      {r.size_mb}M
                    </span>
                    <Copy size={10} color="var(--text-muted)" />
                  </button>
                ))}
              </div>
            </div>
          </>
        )}
      </div>
    </aside>
  );
}

import { Copy } from "lucide-react";
import { useState } from "react";
import { artifactUrl, copyToClipboard } from "../api/client";
import { ExecutionStream } from "../components/ExecutionStream";
import { GripperCaliper } from "../components/GripperCaliper";
import { mapGripper01, normalizeGripperKnots } from "../domain/roboticsMath";
import type { JobSummary, LightboxItem, OverviewPayload } from "../types";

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
  onInspectGallery: (items: LightboxItem[], index: number) => void;
  onToast: (kind: "info" | "success" | "warn" | "error", msg: string) => void;
}

const PROBE_GATES = [
  {
    id: "eye_ar",
    title: "01 · 眼对账 (eye_ar)",
    badge: "Zero Motion",
    summary: "把 live_ba 算出的指尖 E* 坐标轴叠画进真实 640×480 头摄画面，与 URDF CAD 外参直观对比。",
    cmd: "python -m robot_posture.live_probe_cli --check eye_ar --exec-mode dry_run --camera live --compare-cad-extrinsic --out-dir inference/rollouts/probe_01_eye",
    localAction: "embodiment_probe_eye_dry",
  },
  {
    id: "gripper_ruler",
    title: "02 · 爪对账 (gripper_ruler)",
    badge: "Arms Locked",
    summary: "测试 Pika 96.7 / 48.35 / 0 mm → AutoLife 90 (饱和) / 48.35 / 0 mm 1:1 物理开度与 4 点分段电机角映射，用物理卡尺实测对账。",
    cmd: "python -m robot_posture.live_probe_cli --check gripper_ruler --exec-mode step_confirm --arm right --out-dir inference/rollouts/probe_02_gripper",
    localAction: null,
  },
  {
    id: "tip_forward",
    title: "03a · 手直推 (tip_forward)",
    badge: "+30 mm",
    summary: "沿规范指尖局部 +X 方向直推 30mm，验证桌面高度保护 (0.76m) 与坐标轴朝向一致。",
    cmd: "python -m robot_posture.live_probe_cli --check tip_forward --exec-mode step_confirm --camera live --arm right --delta-mm 30 --table-height-m 0.76 --out-dir inference/rollouts/probe_03a_forward",
    localAction: null,
  },
  {
    id: "tip_pivot_arc",
    title: "03b · 指尖圆弧 (tip_pivot_arc)",
    badge: "±20° Pivot",
    summary: "绕指尖局部 +Z 原地纯旋转 20° 往返，验证四连杆杠杆臂平移补偿无圆心偏移。",
    cmd: "python -m robot_posture.live_probe_cli --check tip_pivot_arc --exec-mode step_confirm --camera live --arm right --angle-deg 20 --table-height-m 0.76 --out-dir inference/rollouts/probe_03b_arc",
    localAction: null,
  },
];

const fmtLateralMm = (yM: number) =>
  `${yM >= 0 ? "左" : "右"} ${(Math.abs(yM) * 1000).toFixed(1)}`;

const ARM_JOINT_NAMES = [
  "肩内轴",
  "肩外轴",
  "上臂旋转",
  "肘关节",
  "前臂旋转",
  "腕上轴",
  "腕下轴",
];

export function CalibrationView({
  overview,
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
  const [profileTab, setProfileTab] = useState<
    "gripper" | "snapshot" | "pika" | "real" | "model" | "probes"
  >("gripper");
  const [selectedProbeId, setSelectedProbeId] = useState<string>("eye_ar");
  const [caliperFocusM, setCaliperFocusM] = useState<number | null>(null);

  const emb = overview.configs.embodiment.data || {};
  const snap = overview.autolife_snapshot ?? null;
  const presets = emb.active_presets || {};
  const pikaCams = emb.pika?.cameras || {};
  const pikaGrip = emb.pika?.gripper || {};
  const autoKnots = normalizeGripperKnots(emb.autolife?.gripper?.calibration_knots_deg_m);
  const autoMaxOpenM = autoKnots[0][1];
  const pikaMaxOpenM = pikaGrip.max_open_m ?? 0.0967;
  const liveRightOpenM =
    snap?.right_gripper_01 != null
      ? mapGripper01(snap.right_gripper_01, pikaMaxOpenM, autoKnots).autolifeMm / 1000
      : null;
  const liveLeftOpenM =
    snap?.left_gripper_01 != null
      ? mapGripper01(snap.left_gripper_01, pikaMaxOpenM, autoKnots).autolifeMm / 1000
      : null;
  const autolifeCams = emb.autolife?.cameras || {};
  const autolifeExts = emb.autolife?.extrinsics_presets || {};
  const calImages = overview.verification.media.filter((m) =>
    ["stage_2", "stage_4"].includes(m.stage)
  );
  const galleryItems: LightboxItem[] = calImages.map((img) => ({
    url: artifactUrl(img.url),
    title: `${img.stage} / ${img.name}`,
    relPath: img.rel_path,
  }));

  const activeProbe = PROBE_GATES.find((g) => g.id === selectedProbeId) || PROBE_GATES[0];

  const renderCameraTable = (cams: Record<string, any>) => (
    <div className="kv-list">
      {["head", "left_wrist", "right_wrist"].map((cam) => {
        const c = cams[cam] || {};
        return (
          <div className="kv-row" key={cam}>
            <span className="kv-key mono">{cam}</span>
            <span className="kv-val">
              {c.width ?? 640}×{c.height ?? 480} · fx {c.fx?.toFixed?.(1) ?? "—"} · fy{" "}
              {c.fy?.toFixed?.(1) ?? "—"}
            </span>
          </div>
        );
      })}
    </div>
  );

  const renderExtrinsicTable = (presetObj: Record<string, any> | undefined) => {
    if (!presetObj) return <div className="empty-box">该外参预设未定义</div>;
    return (
      <div className="kv-list">
        {Object.entries(presetObj).map(([cam, cfg]) => {
          const t = Array.isArray((cfg as any)?.t_m)
            ? (cfg as any).t_m.map((n: number) => `${(n * 1000).toFixed(1)}`).join(", ")
            : "—";
          return (
            <div className="kv-row" key={cam}>
              <span className="kv-key mono">{cam}</span>
              <span className="kv-val">[{t}] mm</span>
            </div>
          );
        })}
      </div>
    );
  };

  return (
    <div className="main-pane">
      <div className="main-scroll">
        <div className="view-header">
          <div className="view-title-block">
            <div className="eyebrow">02 / Embodiment &amp; Virtual Camera</div>
            <h1 className="serif-title">跨本体标定与真机对账</h1>
            <div className="view-subtitle">
              <span>真机 live_ba 与仿真 urdf_cad 强解耦 · 三路虚拟相机 · 三关确定性探针</span>
            </div>
          </div>
          <div className="header-actions">
            <button className="btn" onClick={() => onStartSafeJob("embodiment_prepare_solve")}>
              离线核验 AutoLife 快照
            </button>
            <button className="btn btn-primary" onClick={() => onStartSafeJob("embodiment_prepare_mock")}>
              ROS 2 收敛 Mock
            </button>
          </div>
        </div>

        <div className="metric-strip">
          <div className="metric-cell">
            <span className="metric-label">Pika Hand-Eye</span>
            <div className="metric-value-row">
              <span
                className="metric-value"
                style={{ fontSize: 19 }}
                title={presets.pika_extrinsic_preset || "checkerboard"}
              >
                {presets.pika_extrinsic_preset || "checkerboard"}
              </span>
            </div>
          </div>
          <div className="metric-cell">
            <span className="metric-label">AutoLife Real</span>
            <div className="metric-value-row">
              <span className="metric-value" style={{ fontSize: 19 }}>
                {presets.autolife_real_extrinsic_preset || "live_ba"}
              </span>
            </div>
            <span className="metric-sub sage">Zero URDF</span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Simulation Model</span>
            <div className="metric-value-row">
              <span className="metric-value" style={{ fontSize: 19 }}>
                {presets.autolife_model_extrinsic_preset || "urdf_cad"}
              </span>
            </div>
            <span className="metric-sub">Rerun / 7-DOF IK</span>
          </div>
          <div className="metric-cell">
            <span className="metric-label">Gripper Span</span>
            <div className="metric-value-row">
              <span className="metric-value" style={{ fontSize: 19 }}>
                {((pikaGrip.max_open_m ?? 0.0967) * 1000).toFixed(1)} ↔{" "}
                {(autoMaxOpenM * 1000).toFixed(0)}
              </span>
              <span className="metric-sub">mm</span>
            </div>
          </div>
        </div>

        <div className="hero-card">
          <div className="hero-card-header">
            <div className="underline-tabs">
              <button
                className={`utab ${profileTab === "gripper" ? "active" : ""}`}
                onClick={() => setProfileTab("gripper")}
              >
                双端夹爪卡尺
              </button>
              {snap && (
                <button
                  className={`utab ${profileTab === "snapshot" ? "active" : ""}`}
                  onClick={() => setProfileTab("snapshot")}
                >
                  310 实机快照
                </button>
              )}
              <button
                className={`utab ${profileTab === "pika" ? "active" : ""}`}
                onClick={() => setProfileTab("pika")}
              >
                Pika D405
              </button>
              <button
                className={`utab ${profileTab === "real" ? "active" : ""}`}
                onClick={() => setProfileTab("real")}
              >
                真机 live_ba
              </button>
              <button
                className={`utab ${profileTab === "model" ? "active" : ""}`}
                onClick={() => setProfileTab("model")}
              >
                模型 urdf_cad
              </button>
              <button
                className={`utab ${profileTab === "probes" ? "active" : ""}`}
                onClick={() => setProfileTab("probes")}
              >
                三关探针
              </button>
            </div>
            <button
              className="btn-ghost"
              style={{ fontSize: 12, padding: "4px 8px" }}
              onClick={() =>
                onStartSafeJob("pytest", {
                  module:
                    profileTab === "gripper"
                      ? "gripper_mapping"
                      : profileTab === "probes" || profileTab === "snapshot"
                        ? "robot_posture"
                        : "virtual_camera",
                })
              }
            >
              {profileTab === "gripper"
                ? "gripper_mapping"
                : profileTab === "probes" || profileTab === "snapshot"
                  ? "robot_posture"
                  : "virtual_camera"}{" "}
              单测 →
            </button>
          </div>

          <div className="hero-card-body">
            {profileTab === "gripper" && (
              <div style={{ marginBottom: 22 }}>
                <GripperCaliper
                  pikaMaxOpenM={emb.pika?.gripper?.max_open_m ?? 0.0967}
                  rawKnots={emb.autolife?.gripper?.calibration_knots_deg_m}
                  liveOpenM={liveRightOpenM ?? liveLeftOpenM}
                  focusOpenM={caliperFocusM}
                />
              </div>
            )}

            {profileTab === "snapshot" && snap && (
              <div style={{ marginBottom: 22, display: "flex", flexDirection: "column", gap: 16 }}>
                <div style={{ display: "flex", alignItems: "baseline", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
                  <p style={{ margin: 0, fontSize: 12.5, color: "var(--text-secondary)", lineHeight: 1.65 }}>
                    以底盘基准 <code className="mono">Link_Zero_Point</code> 为原点：面向机器人前进方向，
                    <code className="mono">+X</code> 向前、<code className="mono">+Y</code> 向左、<code className="mono">+Z</code> 向上（负 Y 为右侧）。
                  </p>
                  <span className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                    node {snap.node_id}
                    {snap.sync_delta_ms != null ? ` · EEF↔Joints Δt ${snap.sync_delta_ms.toFixed(3)}ms` : ""}
                  </span>
                </div>

                <div className="equal-grid">
                  <div className="insp-card">
                    <div className="insp-heading">
                      <span>双腕法兰与头颈位姿 (mm)</span>
                      <span className="mono" style={{ textTransform: "none" }}>
                        双腕间距 {snap.bimanual_wrist_sep_mm.toFixed(1)} mm
                      </span>
                    </div>
                    <div className="kv-list">
                      <div className="kv-row">
                        <span className="kv-key">左腕法兰 (L-EEF)</span>
                        <span className="kv-val">
                          前 {(snap.left_pos_m[0] * 1000).toFixed(1)} · {fmtLateralMm(snap.left_pos_m[1])} · 高 {(snap.left_pos_m[2] * 1000).toFixed(1)}
                        </span>
                      </div>
                      <div className="kv-row">
                        <span className="kv-key">右腕法兰 (R-EEF)</span>
                        <span className="kv-val">
                          前 {(snap.right_pos_m[0] * 1000).toFixed(1)} · {fmtLateralMm(snap.right_pos_m[1])} · 高 {(snap.right_pos_m[2] * 1000).toFixed(1)}
                        </span>
                      </div>
                      {snap.head_pos_m && (
                        <div className="kv-row">
                          <span className="kv-key">头部连杆 (Head Link)</span>
                          <span className="kv-val">
                            前 {(snap.head_pos_m[0] * 1000).toFixed(1)} · {fmtLateralMm(snap.head_pos_m[1])} · 高 {(snap.head_pos_m[2] * 1000).toFixed(1)}
                          </span>
                        </div>
                      )}
                      {(liveLeftOpenM != null || liveRightOpenM != null) && (
                        <div className="kv-row">
                          <span className="kv-key">双爪实测物理开度</span>
                          <button
                            className="btn-ghost mono"
                            style={{ fontSize: 11.5, padding: "1px 6px", color: "var(--accent)" }}
                            onClick={() => {
                              setCaliperFocusM(liveRightOpenM ?? liveLeftOpenM);
                              setProfileTab("gripper");
                            }}
                            title="点击在 1:1 物理卡尺与 4 点电机曲线上查看此开度"
                          >
                            L {liveLeftOpenM != null ? (liveLeftOpenM * 1000).toFixed(2) : "—"} / R{" "}
                            {liveRightOpenM != null ? (liveRightOpenM * 1000).toFixed(2) : "—"} mm →
                          </button>
                        </div>
                      )}
                    </div>
                  </div>

                  <div className="insp-card">
                    <div className="insp-heading">
                      <span>腰腿微蹲与颈部视线角 (deg)</span>
                    </div>
                    <div className="kv-list">
                      {snap.leg_waist_deg && (
                        <>
                          <div className="kv-row">
                            <span className="kv-key">踝关节 / 膝关节</span>
                            <span className="kv-val">
                              {snap.leg_waist_deg[0].toFixed(2)}° / {snap.leg_waist_deg[1].toFixed(2)}°
                            </span>
                          </div>
                          <div className="kv-row">
                            <span className="kv-key">腰部俯仰 / 腰部旋转</span>
                            <span className="kv-val">
                              {snap.leg_waist_deg[2].toFixed(2)}° / {snap.leg_waist_deg[3].toFixed(2)}°
                            </span>
                          </div>
                        </>
                      )}
                      {snap.neck_deg && (
                        <div className="kv-row">
                          <span className="kv-key">颈部侧倾 / 俯仰(低头) / 旋转</span>
                          <span className="kv-val">
                            {snap.neck_deg[0].toFixed(2)}° / {snap.neck_deg[1].toFixed(2)}° / {snap.neck_deg[2].toFixed(2)}°
                          </span>
                        </div>
                      )}
                    </div>
                  </div>
                </div>

                {snap.left_arm_deg && snap.right_arm_deg && (
                  <div className="insp-card">
                    <div className="insp-heading">
                      <span>双臂 7-DOF 复位实测关节角 (deg)</span>
                      <span className="mono" style={{ textTransform: "none" }}>{snap.path}</span>
                    </div>
                    <table className="clean-table">
                      <thead>
                        <tr>
                          <th>Axis</th>
                          {ARM_JOINT_NAMES.map((jn, i) => (
                            <th key={jn}>
                              J{i} · {jn}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        <tr>
                          <td className="mono" style={{ color: "var(--accent)", fontWeight: 500 }}>Left</td>
                          {snap.left_arm_deg.slice(0, 7).map((deg, i) => (
                            <td key={i} className="mono">{deg.toFixed(2)}°</td>
                          ))}
                        </tr>
                        <tr>
                          <td className="mono" style={{ fontWeight: 500 }}>Right</td>
                          {snap.right_arm_deg.slice(0, 7).map((deg, i) => (
                            <td key={i} className="mono">{deg.toFixed(2)}°</td>
                          ))}
                        </tr>
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}

            {profileTab === "pika" && (
              <div className="equal-grid" style={{ marginBottom: 22 }}>
                <div className="insp-card">
                  <div className="insp-heading">
                    <span>Pika D405 Intrinsics</span>
                  </div>
                  {renderCameraTable(pikaCams)}
                </div>
                <div className="insp-card">
                  <div className="insp-heading">
                    <span>Extrinsics · {presets.pika_extrinsic_preset || "checkerboard_handeye"}</span>
                  </div>
                  {renderExtrinsicTable(
                    emb.pika?.extrinsics_presets?.[presets.pika_extrinsic_preset || "checkerboard_handeye"]
                  )}
                </div>
              </div>
            )}

            {profileTab === "real" && (
              <div className="equal-grid" style={{ marginBottom: 22 }}>
                <div className="insp-card">
                  <div className="insp-heading">
                    <span>AutoLife 310 Intrinsics</span>
                  </div>
                  {renderCameraTable(autolifeCams)}
                </div>
                <div className="insp-card">
                  <div className="insp-heading">
                    <span>Live BA Extrinsics</span>
                  </div>
                  {renderExtrinsicTable(
                    autolifeExts[presets.autolife_real_extrinsic_preset || "live_ba"]
                  )}
                </div>
              </div>
            )}

            {profileTab === "model" && (
              <div className="equal-grid" style={{ marginBottom: 22 }}>
                <div className="insp-card">
                  <div className="insp-heading">
                    <span>URDF CAD Extrinsics</span>
                  </div>
                  {renderExtrinsicTable(
                    autolifeExts[presets.autolife_model_extrinsic_preset || "urdf_cad"]
                  )}
                </div>
                <div className="insp-card">
                  <div className="insp-heading">
                    <span>Decoupling Invariant</span>
                  </div>
                  <p style={{ margin: 0, fontSize: 12.5, color: "var(--text-secondary)", lineHeight: 1.7 }}>
                    <code className="mono">urdf_cad</code> 仅用于 Rerun 与 7-DOF 离线仿真；真机推理强制绑定{" "}
                    <code className="mono">live_ba</code> 消除前额相机横向安装偏置。
                  </p>
                </div>
              </div>
            )}

            {profileTab === "probes" && (
              <div style={{ marginBottom: 22 }}>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 14 }}>
                  {PROBE_GATES.map((g) => (
                    <button
                      key={g.id}
                      className={`mini-pill ${selectedProbeId === g.id ? "active" : ""}`}
                      onClick={() => setSelectedProbeId(g.id)}
                    >
                      {g.title}
                    </button>
                  ))}
                </div>
                <div className="sub-panel">
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 6 }}>
                    <span style={{ fontWeight: 500, fontSize: 13 }}>{activeProbe.title}</span>
                    <span className="meta-chip sage">{activeProbe.badge}</span>
                  </div>
                  <p style={{ margin: "0 0 12px", fontSize: 12.5, color: "var(--text-secondary)" }}>
                    {activeProbe.summary}
                  </p>
                  <div className="cmd-preview" style={{ marginBottom: 10 }}>
                    <span className="mono">{activeProbe.cmd}</span>
                    <button
                      className="icon-btn"
                      onClick={async () => {
                        const ok = await copyToClipboard(activeProbe.cmd);
                        onToast(ok ? "success" : "error", ok ? "已复制机载探针命令" : "复制失败");
                      }}
                    >
                      <Copy size={12} />
                    </button>
                  </div>
                  {activeProbe.localAction && (
                    <button
                      className="btn"
                      onClick={() => onStartSafeJob(activeProbe.localAction!)}
                    >
                      本地 Mock 试跑
                    </button>
                  )}
                </div>
              </div>
            )}

            <div style={{ paddingTop: 18, borderTop: "1px solid var(--border-hairline)" }}>
              <div className="insp-heading">
                <span>Calibration Proof Figures ({calImages.length})</span>
              </div>
              <div className="proof-grid">
                {calImages.map((img, idx) => (
                  <div
                    key={img.rel_path}
                    className="proof-card"
                    onClick={() => onInspectGallery(galleryItems, idx)}
                  >
                    <img src={artifactUrl(img.url)} alt={img.name} />
                    <div className="proof-caption">
                      <span className="mono" style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                        {img.name}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>

        <ExecutionStream
          viewId="calibration"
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

import { Lock } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { fetchDataset20DStats } from "../api/client";
import { CONTRACT_20D_SPECS, isLeftArmIdentityLocked } from "../domain/roboticsMath";
import type { Dataset20DStats, DatasetInfo } from "../types";

interface Props {
  datasets: DatasetInfo[];
  selectedPath: string;
  onSelectPath?: (path: string) => void;
}

export function Pose20DLens({ datasets, selectedPath, onSelectPath }: Props) {
  const lerobot = useMemo(
    () => datasets.filter((d) => d.kind === "lerobot_pi05"),
    [datasets]
  );
  const activePath =
    lerobot.find((d) => d.path === selectedPath)?.path || lerobot[0]?.path || "";

  const [stats, setStats] = useState<Dataset20DStats | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [tensorKey, setTensorKey] = useState<"action" | "observation_state">("action");
  const [hoverDim, setHoverDim] = useState<number | null>(null);

  useEffect(() => {
    setStats(null);
    if (!activePath) {
      setLoading(false);
      setErr(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setErr(null);
    fetchDataset20DStats(activePath)
      .then((res) => {
        if (!cancelled) setStats(res);
      })
      .catch((e) => {
        if (!cancelled) {
          setStats(null);
          setErr(e instanceof Error ? e.message : "加载统计量失败");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activePath]);

  const vec = stats ? stats[tensorKey] : null;
  const leftLocked =
    tensorKey === "observation_state" &&
    isLeftArmIdentityLocked(vec?.min, vec?.max);

  const scale = useMemo(() => {
    if (!vec?.min || !vec?.max) return { lo: -1, hi: 1 };
    const allVals = [...(vec.min || []), ...(vec.max || [])].filter(Number.isFinite);
    if (!allVals.length) return { lo: -1, hi: 1 };
    const lo = Math.min(-0.15, ...allVals);
    const hi = Math.max(1.02, ...allVals);
    const span = Math.max(1e-3, hi - lo);
    const pad = span * 0.04;
    return { lo: lo - pad, hi: lo + span + pad };
  }, [vec]);

  const toPct = (v: number) =>
    Math.max(0, Math.min(100, ((v - scale.lo) / (scale.hi - scale.lo)) * 100));

  const zeroPct = toPct(0);
  const activeDimIdx = hoverDim ?? 10;
  const activeSpec = CONTRACT_20D_SPECS[activeDimIdx];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 10,
          flexWrap: "wrap",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <button
            className={`mini-pill ${tensorKey === "action" ? "active" : ""}`}
            onClick={() => setTensorKey("action")}
          >
            50-Step Chunk Action (20D)
          </button>
          <button
            className={`mini-pill ${tensorKey === "observation_state" ? "active" : ""}`}
            onClick={() => setTensorKey("observation_state")}
          >
            observation.state (20D)
          </button>
          {leftLocked && (
            <span className="meta-chip sage" title="双爪互锚契约下左爪位姿恒为 I_4 单位阵 [0,0,0, 1,0,0, 0,1,0]">
              <Lock size={10} style={{ marginRight: 4, verticalAlign: -1 }} />
              Left E* = I₄ 代数恒锁
            </span>
          )}
          {stats?.calibration_fingerprint && (
            <span className="meta-chip mono" title="标定指纹">
              fp:{stats.calibration_fingerprint.slice(0, 10)}
            </span>
          )}
        </div>

        {lerobot.length > 1 && onSelectPath && (
          <select
            className="chip-select mono"
            style={{ maxWidth: 260 }}
            value={activePath}
            onChange={(e) => onSelectPath(e.target.value)}
          >
            {lerobot.map((d) => (
              <option key={d.path} value={d.path}>
                {d.name}
              </option>
            ))}
          </select>
        )}
      </div>

      {loading ? (
        <div className="empty-box">正在读取 20D 分位数契约文件...</div>
      ) : err || !vec?.q01 || !vec?.q99 ? (
        <div className="empty-box">{err || "该数据集暂无 20D 分位数统计量"}</div>
      ) : (
        <>
          <div className="pose20d-grid">
            {CONTRACT_20D_SPECS.map((spec) => {
              const i = spec.index;
              const minV = vec.min?.[i] ?? 0;
              const q01V = vec.q01?.[i] ?? minV;
              const q50V = vec.q50?.[i] ?? vec.mean?.[i] ?? 0;
              const q99V = vec.q99?.[i] ?? minV;
              const maxV = vec.max?.[i] ?? q99V;

              const pMin = toPct(minV);
              const pMax = toPct(maxV);
              const pQ01 = toPct(q01V);
              const pQ99 = toPct(q99V);
              const pQ50 = toPct(q50V);
              const isLocked = leftLocked && i < 9;
              const isHovered = activeDimIdx === i;

              return (
                <div
                  key={i}
                  className={`pose20d-row ${isHovered ? "hovered" : ""}`}
                  onMouseEnter={() => setHoverDim(i)}
                >
                  <span className="pose20d-label mono">
                    <span style={{ color: spec.arm === "left" ? "var(--accent)" : "var(--sage)" }}>
                      {spec.shortLabel}
                    </span>
                  </span>

                  <div className="pose20d-track">
                    {/* Zero reference hairline */}
                    <div className="pose20d-zero" style={{ left: `${zeroPct}%` }} />
                    {/* Full [min, max] whisker */}
                    <div
                      className="pose20d-whisker"
                      style={{
                        left: `${pMin}%`,
                        width: `${Math.max(0.5, pMax - pMin)}%`,
                      }}
                    />
                    {/* [q01, q99] active training normalization band */}
                    <div
                      className={`pose20d-band ${spec.arm === "left" ? "left" : "right"} ${isLocked ? "locked" : ""}`}
                      style={{
                        left: `${pQ01}%`,
                        width: `${Math.max(0.8, pQ99 - pQ01)}%`,
                      }}
                    />
                    {/* q50 median tick */}
                    <div className="pose20d-median" style={{ left: `${pQ50}%` }} />
                  </div>

                  <span className="pose20d-range mono">
                    [{q01V.toFixed(3)}, {q99V.toFixed(3)}]
                  </span>
                </div>
              );
            })}
          </div>

          <div className="sub-panel" style={{ padding: "9px 12px", display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 10 }}>
            <div className="mono" style={{ fontSize: 11.5 }}>
              <strong>Dim {activeSpec.index} ({activeSpec.shortLabel})</strong>
              {" · "}min={vec.min?.[activeDimIdx]?.toFixed(4)}
              {" · "}q01=<strong>{vec.q01?.[activeDimIdx]?.toFixed(4)}</strong>
              {" · "}q50={vec.q50?.[activeDimIdx]?.toFixed(4)}
              {" · "}q99=<strong>{vec.q99?.[activeDimIdx]?.toFixed(4)}</strong>
              {" · "}max={vec.max?.[activeDimIdx]?.toFixed(4)}
            </div>
            {stats?.meta?.compose_verify_max_pos_err_m !== undefined && (
              <span className="meta-chip sage mono">
                SE(3) 连乘校验误差: {(Number(stats.meta.compose_verify_max_pos_err_m) * 1000).toFixed(4)} mm
              </span>
            )}
          </div>
        </>
      )}
    </div>
  );
}

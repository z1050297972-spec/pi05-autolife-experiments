import { Moon, PanelLeft, PanelRight, RefreshCw, Sun } from "lucide-react";
import type {
  GpuInfo,
  NavView,
  ThemeMode,
  WorkstationServiceStatus,
} from "../types";

const VIEW_LABELS: Record<NavView, string> = {
  data: "01 / 数据清洗与切段",
  calibration: "02 / 跨本体标定与对账",
  training: "03 / 方案 A·B 微调",
  verification: "04 / 离线门禁与闭环仿真",
  deploy: "05 / 双端推理部署",
};

interface Props {
  activeView: NavView;
  gpus: GpuInfo[];
  wsService?: WorkstationServiceStatus;
  theme: ThemeMode;
  onToggleTheme: () => void;
  showSidebar: boolean;
  onToggleSidebar: () => void;
  showInspector: boolean;
  onToggleInspector: () => void;
  onRefresh: () => void;
  refreshing: boolean;
  runningJobCount: number;
  onOpenShortcuts: () => void;
}

export function TopBar({
  activeView,
  gpus,
  wsService,
  theme,
  onToggleTheme,
  showSidebar,
  onToggleSidebar,
  showInspector,
  onToggleInspector,
  onRefresh,
  refreshing,
  runningJobCount,
  onOpenShortcuts,
}: Props) {
  const totalUsed = gpus.reduce((acc, g) => acc + g.memory_used_gb, 0);
  const maxUtil = gpus.reduce((acc, g) => Math.max(acc, g.utilization_pct), 0);
  const gpuLabel =
    gpus.length > 0 ? `${gpus.length}×3090 · ${totalUsed.toFixed(1)}G` : "GPU 离线";

  const wsOnline = Boolean(wsService?.online);
  const wsPort = wsService?.port ?? 8080;

  return (
    <header className="ambient-bar">
      <div className="ambient-left">
        {!showSidebar && (
          <button
            className="icon-btn"
            onClick={onToggleSidebar}
            title="展开左侧导航栏 (⌘B)"
            aria-label="展开左侧导航栏"
          >
            <PanelLeft size={14} />
          </button>
        )}
        <span className="mono" style={{ fontSize: 11, letterSpacing: "0.04em" }}>
          {VIEW_LABELS[activeView]}
        </span>
        {runningJobCount > 0 && (
          <span className="meta-chip accent" style={{ marginLeft: 6 }}>
            {runningJobCount} active
          </span>
        )}
      </div>

      <div className="ambient-right">
        <span
          className="hw-status mono"
          title={
            gpus.length > 0
              ? gpus
                  .map(
                    (g) =>
                      `GPU${g.index}: ${g.memory_used_gb}/${g.memory_total_gb}GB (${g.utilization_pct}%, ${g.temperature_c}°C)`
                  )
                  .join(" | ")
              : "未检测到本地 GPU"
          }
        >
          <span className={`dot ${maxUtil > 60 ? "accent pulse" : gpus.length > 0 ? "sage" : "muted"}`} />
          {gpuLabel}
        </span>

        <span
          className="hw-status mono"
          title={
            wsOnline
              ? `工作站推理服务在线 (127.0.0.1:${wsPort}, RTT ${wsService?.latency_ms ?? 0}ms)`
              : `工作站推理服务未启动 (127.0.0.1:${wsPort})`
          }
        >
          <span className={`dot ${wsOnline ? "sage" : "muted"}`} />
          {wsOnline ? `Server :${wsPort}` : `Server idle`}
        </span>

        <div style={{ display: "inline-flex", alignItems: "center", gap: 2 }}>
          <button
            className="icon-btn"
            onClick={onToggleTheme}
            title={theme === "light" ? "切换至深色主题 (⌘⇧L)" : "切换至浅色主题 (⌘⇧L)"}
            aria-label="切换主题"
          >
            {theme === "light" ? <Moon size={13.5} /> : <Sun size={13.5} />}
          </button>

          <button
            className="icon-btn mono"
            onClick={onOpenShortcuts}
            title="键盘快捷键速查 (?)"
            style={{ fontSize: 12 }}
          >
            ?
          </button>

          <button
            className="icon-btn"
            onClick={onRefresh}
            title="刷新工作区数据"
            aria-label="刷新工作区数据"
          >
            <RefreshCw size={13} className={refreshing ? "spin" : ""} />
          </button>

          <button
            className={`icon-btn ${showInspector ? "active" : ""}`}
            onClick={onToggleInspector}
            title="切换右侧规格栏 (⌘I)"
            aria-label="切换右侧规格栏"
          >
            <PanelRight size={14} />
          </button>
        </div>
      </div>
    </header>
  );
}

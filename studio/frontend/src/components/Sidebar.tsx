import { PanelLeft, Search } from "lucide-react";
import type { GitInfo, JobSummary, NavView, TrainingRun } from "../types";

interface Props {
  git: GitInfo;
  activeView: NavView;
  selectedRunId: string;
  expandedJobId: string | null;
  busyAction: string | null;
  onSelectView: (v: NavView) => void;
  onSelectRun: (runId: string) => void;
  trainingRuns: TrainingRun[];
  jobs: JobSummary[];
  testSuiteCount: number;
  onRunPytestAll: () => void;
  onSelectJob: (jobId: string) => void;
  onOpenPalette: () => void;
  onCollapse: () => void;
}

const NAV_ITEMS: { id: NavView; index: string; label: string; shortcut: string }[] = [
  { id: "data", index: "01", label: "数据与对齐", shortcut: "Alt+1" },
  { id: "calibration", index: "02", label: "标定与对账", shortcut: "Alt+2" },
  { id: "training", index: "03", label: "方案微调", shortcut: "Alt+3" },
  { id: "verification", index: "04", label: "门禁与仿真", shortcut: "Alt+4" },
  { id: "deploy", index: "05", label: "双端部署", shortcut: "Alt+5" },
];

export function Sidebar({
  git,
  activeView,
  selectedRunId,
  expandedJobId,
  busyAction,
  onSelectView,
  onSelectRun,
  trainingRuns,
  jobs,
  testSuiteCount,
  onRunPytestAll,
  onSelectJob,
  onOpenPalette,
  onCollapse,
}: Props) {
  return (
    <aside className="sidebar">
      <div className="sidebar-brand-row">
        <div className="brand-lockup">
          <span className="brand-mark">π</span>
          <span className="brand-name">AutoLife Studio</span>
        </div>
        <button
          className="icon-btn"
          onClick={onCollapse}
          title="收起侧栏 (⌘B)"
          aria-label="收起侧栏"
        >
          <PanelLeft size={14} />
        </button>
      </div>

      <button className="sidebar-new-btn" onClick={onOpenPalette}>
        <Search size={13} />
        <span>搜索指令或实验...</span>
        <span className="mono" style={{ marginLeft: "auto", fontSize: 10.5, color: "var(--text-muted)" }}>
          ⌘K
        </span>
      </button>

      <div>
        <div className="sidebar-group-label">Workflow</div>
        <div className="sidebar-list">
          {NAV_ITEMS.map(({ id, index, label, shortcut }) => (
            <button
              key={id}
              className={`nav-item ${activeView === id ? "active" : ""}`}
              onClick={() => onSelectView(id)}
              title={`${label} (${shortcut})`}
            >
              <span className="nav-index">{index}</span>
              <span style={{ flex: 1 }}>{label}</span>
              <span className="nav-shortcut mono">{index.slice(1)}</span>
            </button>
          ))}
        </div>
      </div>

      {jobs.length > 0 && (
        <div>
          <div className="sidebar-group-label">Active Tasks</div>
          <div className="sidebar-list">
            {jobs.slice(0, 4).map((job) => (
              <button
                key={job.id}
                className={`session-item ${expandedJobId === job.id ? "active" : ""}`}
                onClick={() => onSelectJob(job.id)}
                title={job.command}
              >
                <span
                  className={`dot ${
                    job.status === "running"
                      ? "accent pulse"
                      : job.status === "passed"
                        ? "sage"
                        : "danger"
                  }`}
                />
                <span className="session-item-name">{job.title}</span>
              </button>
            ))}
          </div>
        </div>
      )}

      <div>
        <div className="sidebar-group-label">Recent Runs</div>
        <div className="sidebar-list">
          {trainingRuns.slice(0, 5).map((run) => {
            const isSelected = activeView === "training" && selectedRunId === run.id;
            return (
              <button
                key={run.id}
                className={`session-item ${isSelected ? "active" : ""}`}
                onClick={() => onSelectRun(run.id)}
                title={`${run.log_file} · step ${run.latest_step}/${run.total_steps}`}
              >
                <span className={`dot ${run.status === "running" ? "accent pulse" : "sage"}`} />
                <span className="session-item-name mono" style={{ fontSize: 11.5 }}>
                  {run.id.replace(/^pi05_/, "")}
                </span>
                <span className="mono" style={{ fontSize: 10, color: "var(--text-muted)" }}>
                  {run.latest_step > 0 ? `${(run.latest_step / 1000).toFixed(1)}k` : ""}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      <div className="sidebar-footer">
        <button
          className="pytest-link"
          disabled={busyAction === "pytest"}
          onClick={onRunPytestAll}
          title="运行全仓 pytest 回归测试"
        >
          <span className="dot sage" />
          <span className="mono" style={{ fontSize: 11.5 }}>
            {busyAction === "pytest" ? "Running pytest..." : `pytest · ${testSuiteCount} suites`}
          </span>
        </button>
        <span className="mono" style={{ fontSize: 10.5, color: "var(--text-muted)" }}>
          {git.branch}
        </span>
      </div>
    </aside>
  );
}

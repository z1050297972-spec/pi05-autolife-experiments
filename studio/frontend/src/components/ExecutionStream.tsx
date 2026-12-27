import { ChevronDown, ChevronRight, Copy, Square, Trash2, X } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { copyToClipboard } from "../api/client";
import { VIEW_ACTION_MAP } from "../domain/roboticsMath";
import type { JobSummary, NavView } from "../types";

interface Props {
  viewId?: NavView;
  jobs: JobSummary[];
  expandedJobId: string | null;
  focusSeq?: number;
  onSelectJob: (id: string | null) => void;
  onCancelJob: (id: string) => void;
  onDeleteJob: (id: string) => void;
  onClearFinished: () => void;
  onToast: (kind: "info" | "success" | "warn" | "error", msg: string) => void;
  staticLogTitle?: string;
  staticLogSubtitle?: string;
  staticLogLines?: string[];
  staticLogRunning?: boolean;
}

function AutoScrollLog({ text }: { text: string }) {
  const preRef = useRef<HTMLPreElement>(null);
  const stickBottomRef = useRef(true);

  useEffect(() => {
    const el = preRef.current;
    if (el && stickBottomRef.current) {
      el.scrollTop = el.scrollHeight;
    }
  }, [text]);

  const handleScroll = () => {
    const el = preRef.current;
    if (!el) return;
    stickBottomRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 28;
  };

  return (
    <pre ref={preRef} className="terminal-box" onScroll={handleScroll}>
      {text}
    </pre>
  );
}

export function ExecutionStream({
  viewId,
  jobs,
  expandedJobId,
  focusSeq = 0,
  onSelectJob,
  onCancelJob,
  onDeleteJob,
  onClearFinished,
  onToast,
  staticLogTitle,
  staticLogSubtitle,
  staticLogLines,
  staticLogRunning,
}: Props) {
  const [staticOpen, setStaticOpen] = useState(false);
  const [scopeMode, setScopeMode] = useState<"view" | "all">("all");
  const [nowSec, setNowSec] = useState(() => Date.now() / 1000);
  const cardRefs = useRef<Record<string, HTMLDivElement | null>>({});

  const visibleJobs = useMemo(() => {
    if (!viewId || scopeMode === "all") return jobs;
    const allowed = new Set(VIEW_ACTION_MAP[viewId] || []);
    return jobs.filter(
      (j) => j.status === "running" || j.id === expandedJobId || allowed.has(j.action)
    );
  }, [jobs, viewId, scopeMode, expandedJobId]);

  const hasRunning = jobs.some((j) => j.status === "running");
  const finishedCount = jobs.filter((j) => j.status !== "running").length;

  useEffect(() => {
    if (!hasRunning) return;
    const id = window.setInterval(() => setNowSec(Date.now() / 1000), 500);
    return () => window.clearInterval(id);
  }, [hasRunning]);

  useEffect(() => {
    if (!expandedJobId || focusSeq === 0) return;
    cardRefs.current[expandedJobId]?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [expandedJobId, focusSeq]);

  const handleCopy = async (label: string, content: string) => {
    const ok = await copyToClipboard(content);
    onToast(ok ? "success" : "error", ok ? `已复制${label}` : `复制${label}失败`);
  };

  if (jobs.length === 0 && (!staticLogLines || staticLogLines.length === 0)) {
    return null;
  }

  return (
    <div className="stream-stack">
      {jobs.length >= 2 && (
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            padding: "0 2px 2px",
          }}
        >
          <div style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
            {viewId && (
              <>
                <button
                  className={`mini-pill ${scopeMode === "all" ? "active-muted" : ""}`}
                  onClick={() => setScopeMode("all")}
                >
                  全部任务 ({jobs.length})
                </button>
                <button
                  className={`mini-pill ${scopeMode === "view" ? "active-muted" : ""}`}
                  onClick={() => setScopeMode("view")}
                >
                  本页 ({visibleJobs.length})
                </button>
              </>
            )}
          </div>
          {finishedCount > 0 && (
            <button
              className="btn-ghost"
              style={{ fontSize: 11.5, padding: "2px 8px" }}
              onClick={onClearFinished}
            >
              <Trash2 size={11} /> 清空已完成
            </button>
          )}
        </div>
      )}

      {visibleJobs.map((job) => {
        const isOpen = expandedJobId === job.id;
        const elapsed =
          job.status === "running"
            ? Math.max(0, nowSec - job.started_at)
            : job.duration_s;
        const rawLines = job.lines || [];

        return (
          <div
            key={job.id}
            ref={(el) => {
              cardRefs.current[job.id] = el;
            }}
            className={`step-card ${expandedJobId === job.id ? "step-card-focused" : ""}`}
          >
            <div style={{ display: "flex", alignItems: "center", paddingRight: 8 }}>
              <button
                className="step-card-header"
                onClick={() => onSelectJob(isOpen ? null : job.id)}
              >
                <span className="step-card-left">
                  <span
                    className={`dot ${
                      job.status === "running"
                        ? "accent pulse"
                        : job.status === "passed"
                          ? "sage"
                          : "danger"
                    }`}
                  />
                  <span className="step-card-title">{job.title}</span>
                  <span className="step-card-meta">{job.command}</span>
                </span>
                <span style={{ display: "inline-flex", alignItems: "center", gap: 8, flexShrink: 0 }}>
                  <span className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                    {elapsed.toFixed(1)}s
                  </span>
                  {isOpen ? (
                    <ChevronDown size={13} color="var(--text-muted)" />
                  ) : (
                    <ChevronRight size={13} color="var(--text-muted)" />
                  )}
                </span>
              </button>

              <button
                className="icon-btn"
                onClick={() => void handleCopy("命令", job.command)}
                title="复制命令"
              >
                <Copy size={12} />
              </button>

              {job.status === "running" ? (
                <button
                  className="btn-ghost"
                  style={{ padding: "3px 8px", fontSize: 11.5, color: "var(--danger)" }}
                  onClick={() => onCancelJob(job.id)}
                  title="发送 SIGINT 停止任务"
                >
                  <Square size={9} fill="currentColor" /> 停止
                </button>
              ) : (
                <button
                  className="icon-btn"
                  onClick={() => onDeleteJob(job.id)}
                  title="移除记录"
                >
                  <X size={13} />
                </button>
              )}
            </div>

            {isOpen && (
              <div>
                <AutoScrollLog
                  text={
                    rawLines.length === 0
                      ? "等待输出..."
                      : rawLines.slice(-220).join("\n")
                  }
                />
                {rawLines.length > 0 && (
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      padding: "0 14px 10px",
                      alignItems: "center",
                    }}
                  >
                    <span className="mono" style={{ fontSize: 10.5, color: "var(--text-muted)" }}>
                      exit={job.exit_code ?? "running"} · {job.line_count} lines
                    </span>
                    <button
                      className="btn-ghost"
                      style={{ fontSize: 11, padding: "2px 7px" }}
                      onClick={() => void handleCopy("日志", rawLines.join("\n"))}
                    >
                      <Copy size={10.5} /> 复制日志
                    </button>
                  </div>
                )}
              </div>
            )}
          </div>
        );
      })}

      {staticLogTitle && staticLogLines && staticLogLines.length > 0 && (
        <div className="step-card">
          <div style={{ display: "flex", alignItems: "center", paddingRight: 8 }}>
            <button
              className="step-card-header"
              onClick={() => setStaticOpen((v) => !v)}
            >
              <span className="step-card-left">
                <span className={`dot ${staticLogRunning ? "accent pulse" : "sage"}`} />
                <span className="step-card-title">{staticLogTitle}</span>
                {staticLogSubtitle && <span className="step-card-meta">{staticLogSubtitle}</span>}
              </span>
              {staticOpen ? (
                <ChevronDown size={13} color="var(--text-muted)" />
              ) : (
                <ChevronRight size={13} color="var(--text-muted)" />
              )}
            </button>
            <button
              className="icon-btn"
              onClick={() => void handleCopy("日志", staticLogLines.slice(-30).join("\n"))}
              title="复制训练日志"
            >
              <Copy size={12} />
            </button>
          </div>
          {staticOpen && <AutoScrollLog text={staticLogLines.slice(-22).join("\n")} />}
        </div>
      )}
    </div>
  );
}

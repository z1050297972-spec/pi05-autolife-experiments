import { useCallback, useEffect, useRef, useState } from "react";
import {
  cancelJob,
  clearFinishedJobs,
  deleteJob,
  fetchJob,
  fetchOverview,
  startJob,
  streamJob,
} from "./api/client";
import { CommandPalette } from "./components/CommandPalette";
import { ImageLightbox } from "./components/ImageLightbox";
import { RightInspector } from "./components/RightInspector";
import { SafetyConfirmModal } from "./components/SafetyConfirmModal";
import { ShortcutsModal } from "./components/ShortcutsModal";
import { Sidebar } from "./components/Sidebar";
import { ToastStack } from "./components/ToastStack";
import { TopBar } from "./components/TopBar";
import type {
  ConfirmRequest,
  JobSummary,
  LightboxItem,
  NavView,
  OverviewPayload,
  ThemeMode,
  ToastItem,
} from "./types";
import { CalibrationView } from "./views/CalibrationView";
import { DataView } from "./views/DataView";
import { DeployView } from "./views/DeployView";
import { TrainingView } from "./views/TrainingView";
import { VerificationView } from "./views/VerificationView";

const VALID_VIEWS: readonly NavView[] = [
  "data",
  "calibration",
  "training",
  "verification",
  "deploy",
];

function readStorage<T>(key: string, fallback: T, validate?: (v: unknown) => v is T): T {
  try {
    const raw = window.localStorage.getItem(key);
    if (raw === null) return fallback;
    const parsed: unknown = JSON.parse(raw);
    return validate ? (validate(parsed) ? parsed : fallback) : (parsed as T);
  } catch {
    return fallback;
  }
}

export function App() {
  const [overview, setOverview] = useState<OverviewPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);

  const [theme, setTheme] = useState<ThemeMode>(() =>
    readStorage<ThemeMode>(
      "pi05_studio_theme",
      "light",
      (v): v is ThemeMode => v === "light" || v === "dark"
    )
  );
  const [activeView, setActiveView] = useState<NavView>(() =>
    readStorage<NavView>(
      "pi05_studio_view",
      "training",
      (v): v is NavView => typeof v === "string" && (VALID_VIEWS as readonly string[]).includes(v)
    )
  );
  const [selectedRunId, setSelectedRunId] = useState<string>("");
  const [selectedStageId, setSelectedStageId] = useState<string>("e2e");
  const [deployCheckpoint, setDeployCheckpoint] = useState<string>("");

  const [showSidebar, setShowSidebar] = useState<boolean>(() =>
    readStorage<boolean>("pi05_studio_sidebar", true, (v): v is boolean => typeof v === "boolean")
  );
  const [showInspector, setShowInspector] = useState<boolean>(() =>
    readStorage<boolean>("pi05_studio_inspector", true, (v): v is boolean => typeof v === "boolean")
  );
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);

  const [jobs, setJobs] = useState<JobSummary[]>([]);
  const [expandedJobId, setExpandedJobId] = useState<string | null>(null);
  const [focusSeq, setFocusSeq] = useState(0);

  const [confirmReq, setConfirmReq] = useState<ConfirmRequest | null>(null);
  const [lightbox, setLightbox] = useState<{ items: LightboxItem[]; index: number } | null>(null);
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const streamsRef = useRef<Record<string, () => void>>({});
  const deletedIdsRef = useRef<Set<string>>(new Set());
  const terminalIdsRef = useRef<Set<string>>(new Set());
  const overviewReqSeqRef = useRef(0);
  const launchingRef = useRef(false);
  const attachRef = useRef<(jobId: string) => void>(() => {});

  // Sync theme & preferences to DOM and localStorage
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      window.localStorage.setItem("pi05_studio_theme", JSON.stringify(theme));
    } catch {
      // ignore storage quota errors
    }
  }, [theme]);

  useEffect(() => {
    try {
      window.localStorage.setItem("pi05_studio_view", JSON.stringify(activeView));
      window.localStorage.setItem("pi05_studio_sidebar", JSON.stringify(showSidebar));
      window.localStorage.setItem("pi05_studio_inspector", JSON.stringify(showInspector));
    } catch {
      // ignore
    }
  }, [activeView, showSidebar, showInspector]);

  const addToast = useCallback((kind: ToastItem["kind"], message: string) => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    setToasts((prev) => [...prev.slice(-3), { id, kind, message }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 3800);
  }, []);

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const toggleTheme = useCallback(() => {
    setTheme((prev) => (prev === "light" ? "dark" : "light"));
  }, []);

  const loadOverview = useCallback(async (silent = false) => {
    const reqSeq = ++overviewReqSeqRef.current;
    if (!silent) setRefreshing(true);
    try {
      const data = await fetchOverview();
      if (reqSeq < overviewReqSeqRef.current) return;
      setOverview(data);
      setError(null);
      setSelectedRunId((prev) => prev || data.training.runs[0]?.id || "");
      const toAttach: string[] = [];
      for (const incoming of data.jobs || []) {
        if (deletedIdsRef.current.has(incoming.id)) continue;
        if (incoming.status !== "running") {
          terminalIdsRef.current.add(incoming.id);
        } else if (!terminalIdsRef.current.has(incoming.id) && !streamsRef.current[incoming.id]) {
          toAttach.push(incoming.id);
        }
      }
      setJobs((prev) => {
        const prevById = new Map(prev.map((j) => [j.id, j]));
        const nextList: JobSummary[] = [];
        const seen = new Set<string>();
        for (const incoming of data.jobs || []) {
          if (deletedIdsRef.current.has(incoming.id)) continue;
          const existing = prevById.get(incoming.id);
          const alreadyTerminal =
            terminalIdsRef.current.has(incoming.id) ||
            (existing && existing.status !== "running");
          const merged: JobSummary =
            alreadyTerminal && incoming.status === "running" && existing
              ? existing
              : {
                  ...incoming,
                  lines: existing?.lines ?? incoming.lines,
                };
          nextList.push(merged);
          seen.add(merged.id);
        }
        for (const old of prev) {
          if (
            !seen.has(old.id) &&
            !deletedIdsRef.current.has(old.id) &&
            (streamsRef.current[old.id] || Date.now() / 1000 - old.started_at < 15)
          ) {
            nextList.push(old);
          }
        }
        return nextList.sort((a, b) => b.started_at - a.started_at);
      });
      for (const jid of toAttach) {
        if (!streamsRef.current[jid] && !terminalIdsRef.current.has(jid)) {
          attachRef.current(jid);
        }
      }
    } catch (err) {
      if (reqSeq < overviewReqSeqRef.current) return;
      const hostLabel = window.location.host || "127.0.0.1:8765";
      setError(
        err instanceof Error
          ? `无法连接本地后端 (${hostLabel}): ${err.message}`
          : `无法连接本地后端 (${hostLabel})`
      );
    } finally {
      if (reqSeq === overviewReqSeqRef.current) setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void loadOverview(false);
    const timer = window.setInterval(() => void loadOverview(true), 6000);
    return () => {
      window.clearInterval(timer);
      Object.values(streamsRef.current).forEach((close) => close());
    };
  }, [loadOverview]);

  // Global desktop keyboard system (strictly guarded against inputs & overlapping modals)
  useEffect(() => {
    const anyModalOpen = Boolean(confirmReq || lightbox || paletteOpen || shortcutsOpen);
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inEditable =
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable);

      if ((e.metaKey || e.ctrlKey) && !e.altKey && e.shiftKey && e.key.toLowerCase() === "l") {
        e.preventDefault();
        toggleTheme();
        return;
      }

      if ((e.metaKey || e.ctrlKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === "k") {
        if (confirmReq || lightbox || shortcutsOpen) return;
        e.preventDefault();
        setPaletteOpen((v) => !v);
        return;
      }

      if (anyModalOpen) return;

      if ((e.metaKey || e.ctrlKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === "b") {
        if (inEditable && !e.metaKey) return;
        e.preventDefault();
        setShowSidebar((v) => !v);
        return;
      }

      if ((e.metaKey || e.ctrlKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === "i") {
        if (inEditable && !e.metaKey) return;
        e.preventDefault();
        setShowInspector((v) => !v);
        return;
      }

      if (!inEditable && e.altKey && !e.metaKey && !e.ctrlKey && !e.shiftKey && /^Digit[1-5]$/.test(e.code)) {
        e.preventDefault();
        const idx = Number(e.code.slice(-1)) - 1;
        if (VALID_VIEWS[idx]) setActiveView(VALID_VIEWS[idx]);
        return;
      }

      if (!inEditable && !e.metaKey && !e.ctrlKey && !e.altKey && e.key === "?") {
        e.preventDefault();
        setShortcutsOpen(true);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [confirmReq, lightbox, paletteOpen, shortcutsOpen, toggleTheme]);

  const attachJobStream = useCallback(
    (jobId: string) => {
      if (streamsRef.current[jobId]) return;
      const close = streamJob(jobId, {
        onInit: (job) => {
          if (deletedIdsRef.current.has(job.id)) return;
          setJobs((prev) =>
            [job, ...prev.filter((j) => j.id !== job.id)].sort(
              (a, b) => b.started_at - a.started_at
            )
          );
        },
        onLog: (line) => {
          setJobs((prev) =>
            prev.map((j) =>
              j.id === jobId
                ? {
                    ...j,
                    lines: [...(j.lines || []).slice(-399), line],
                    line_count: j.line_count + 1,
                  }
                : j
            )
          );
        },
        onDone: (job) => {
          const alreadyNotified = terminalIdsRef.current.has(jobId);
          terminalIdsRef.current.add(jobId);
          setJobs((prev) =>
            prev.map((j) => (j.id === jobId ? { ...job, lines: j.lines } : j))
          );
          delete streamsRef.current[jobId];
          if (!alreadyNotified) {
            if (job.status === "passed") {
              addToast("success", `完成：${job.title} (${job.duration_s.toFixed(1)}s)`);
            } else if (job.status === "cancelled") {
              addToast("warn", `已停止：${job.title}`);
            } else {
              addToast("error", `失败 (exit=${job.exit_code})：${job.title}`);
            }
          }
          void loadOverview(true);
        },
        onError: () => {
          delete streamsRef.current[jobId];
        },
      });
      streamsRef.current[jobId] = close;
    },
    [addToast, loadOverview]
  );

  attachRef.current = attachJobStream;

  const launchJob = useCallback(
    async (action: string, params: Record<string, unknown> = {}, confirmed = false) => {
      if (launchingRef.current) return;
      launchingRef.current = true;
      setBusyAction(action);
      try {
        setError(null);
        const created = await startJob(action, params, confirmed);
        setJobs((prev) => [created, ...prev.filter((j) => j.id !== created.id)]);
        setExpandedJobId(created.id);
        setFocusSeq((s) => s + 1);
        attachJobStream(created.id);
        addToast("info", `已启动：${created.title}`);
      } catch (err) {
        const msg = err instanceof Error ? err.message : "启动任务失败";
        setError(msg);
        addToast("error", msg);
      } finally {
        launchingRef.current = false;
        setBusyAction(null);
      }
    },
    [addToast, attachJobStream]
  );

  const handleSelectJob = useCallback(async (jobId: string | null, shouldScroll = false) => {
    setExpandedJobId(jobId);
    if (shouldScroll && jobId) {
      setFocusSeq((s) => s + 1);
    }
    if (!jobId) return;
    if (streamsRef.current[jobId]) return;
    try {
      const full = await fetchJob(jobId);
      if (streamsRef.current[jobId]) return;
      setJobs((prev) => prev.map((j) => (j.id === jobId ? full : j)));
    } catch {
      // ignore
    }
  }, []);

  const handleCancelJob = useCallback(
    async (jobId: string) => {
      const ok = await cancelJob(jobId);
      if (ok) addToast("warn", "已发送 SIGINT 停止信号");
    },
    [addToast]
  );

  const handleDeleteJob = useCallback(async (jobId: string) => {
    deletedIdsRef.current.add(jobId);
    await deleteJob(jobId);
    setJobs((prev) => prev.filter((j) => j.id !== jobId));
    setExpandedJobId((cur) => (cur === jobId ? null : cur));
  }, []);

  const handleClearFinished = useCallback(async () => {
    setJobs((prev) => {
      for (const j of prev) {
        if (j.status !== "running") deletedIdsRef.current.add(j.id);
      }
      return prev.filter((j) => j.status === "running");
    });
    const removed = await clearFinishedJobs();
    if (removed > 0) addToast("info", `已清理 ${removed} 条已完成任务记录`);
  }, [addToast]);

  const handleSelectRun = useCallback((runId: string) => {
    setSelectedRunId(runId);
    setActiveView("training");
  }, []);

  const handleSelectStage = useCallback((stageId: string) => {
    setSelectedStageId(stageId);
    setActiveView("verification");
  }, []);

  const handleDeployCheckpoint = useCallback(
    (ckptPath: string) => {
      setDeployCheckpoint(ckptPath);
      setActiveView("deploy");
      addToast("info", "已将该 Checkpoint 填入双端部署页");
    },
    [addToast]
  );

  if (!overview) {
    return (
      <div
        style={{
          height: "100vh",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          gap: 10,
          background: "var(--bg-canvas)",
        }}
      >
        <div className="brand-mark" style={{ width: 42, height: 42, fontSize: 22 }}>
          π
        </div>
        <h2 className="serif-title" style={{ fontSize: 20 }}>
          π0.5 AutoLife Studio
        </h2>
        <p style={{ color: error ? "var(--danger)" : "var(--text-muted)", fontSize: 13 }}>
          {error || "正在连接本地 aiohttp 工作区服务..."}
        </p>
        {error && (
          <button className="btn" onClick={() => void loadOverview(false)}>
            重试连接
          </button>
        )}
      </div>
    );
  }

  const runningJobCount = jobs.filter((j) => j.status === "running").length;

  return (
    <div className="studio-shell">
      <div className="workspace-body">
        {showSidebar && (
          <Sidebar
            git={overview.git}
            activeView={activeView}
            selectedRunId={selectedRunId}
            expandedJobId={expandedJobId}
            busyAction={busyAction}
            onSelectView={setActiveView}
            onSelectRun={handleSelectRun}
            trainingRuns={overview.training.runs}
            jobs={jobs}
            testSuiteCount={overview.test_modules.length}
            onRunPytestAll={() => void launchJob("pytest", { module: "all" })}
            onSelectJob={(id) => void handleSelectJob(id, true)}
            onOpenPalette={() => setPaletteOpen(true)}
            onCollapse={() => setShowSidebar(false)}
          />
        )}

        <div className="center-column">
          <TopBar
            activeView={activeView}
            gpus={overview.gpus}
            wsService={overview.services?.workstation_inference}
            theme={theme}
            onToggleTheme={toggleTheme}
            showSidebar={showSidebar}
            onToggleSidebar={() => setShowSidebar((v) => !v)}
            showInspector={showInspector}
            onToggleInspector={() => setShowInspector((v) => !v)}
            onRefresh={() => {
              void loadOverview(false);
              addToast("info", "已刷新工作区状态");
            }}
            refreshing={refreshing}
            runningJobCount={runningJobCount}
            onOpenShortcuts={() => setShortcutsOpen(true)}
          />

          {error && (
            <div
              style={{
                margin: "0 44px 8px",
                padding: "8px 14px",
                borderRadius: 9,
                background: "var(--danger-soft)",
                color: "var(--danger)",
                fontSize: 12.5,
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
              }}
            >
              <span>{error}</span>
              <button className="btn-ghost" style={{ padding: "2px 8px" }} onClick={() => setError(null)}>
                关闭
              </button>
            </div>
          )}

          {activeView === "training" && (
          <TrainingView
            overview={overview}
            selectedRunId={selectedRunId}
            onSelectRunId={setSelectedRunId}
            busyAction={busyAction}
            jobs={jobs}
            expandedJobId={expandedJobId}
            focusSeq={focusSeq}
            onSelectJob={(id) => void handleSelectJob(id, false)}
            onCancelJob={(id) => void handleCancelJob(id)}
            onDeleteJob={(id) => void handleDeleteJob(id)}
            onClearFinished={() => void handleClearFinished()}
            onStartSafeJob={(a, p) => void launchJob(a, p, false)}
            onRequestConfirm={setConfirmReq}
            onInspectGallery={(items, index) => setLightbox({ items, index })}
            onDeployCheckpoint={handleDeployCheckpoint}
            onToast={addToast}
          />
        )}

        {activeView === "data" && (
          <DataView
            overview={overview}
            jobs={jobs}
            expandedJobId={expandedJobId}
            focusSeq={focusSeq}
            onSelectJob={(id) => void handleSelectJob(id, false)}
            onCancelJob={(id) => void handleCancelJob(id)}
            onDeleteJob={(id) => void handleDeleteJob(id)}
            onClearFinished={() => void handleClearFinished()}
            onStartSafeJob={(a, p) => void launchJob(a, p, false)}
            onRequestConfirm={setConfirmReq}
            onToast={addToast}
          />
        )}

        {activeView === "calibration" && (
          <CalibrationView
            overview={overview}
            jobs={jobs}
            expandedJobId={expandedJobId}
            focusSeq={focusSeq}
            onSelectJob={(id) => void handleSelectJob(id, false)}
            onCancelJob={(id) => void handleCancelJob(id)}
            onDeleteJob={(id) => void handleDeleteJob(id)}
            onClearFinished={() => void handleClearFinished()}
            onStartSafeJob={(a, p) => void launchJob(a, p, false)}
            onInspectGallery={(items, index) => setLightbox({ items, index })}
            onToast={addToast}
          />
        )}

        {activeView === "verification" && (
          <VerificationView
            overview={overview}
            selectedStageId={selectedStageId}
            onSelectStageId={setSelectedStageId}
            jobs={jobs}
            expandedJobId={expandedJobId}
            focusSeq={focusSeq}
            onSelectJob={(id) => void handleSelectJob(id, false)}
            onCancelJob={(id) => void handleCancelJob(id)}
            onDeleteJob={(id) => void handleDeleteJob(id)}
            onClearFinished={() => void handleClearFinished()}
            onStartSafeJob={(a, p) => void launchJob(a, p, false)}
            onInspectGallery={(items, index) => setLightbox({ items, index })}
            onToast={addToast}
          />
        )}

        {activeView === "deploy" && (
          <DeployView
            overview={overview}
            preselectedCheckpoint={deployCheckpoint}
            jobs={jobs}
            expandedJobId={expandedJobId}
            focusSeq={focusSeq}
            onSelectJob={(id) => void handleSelectJob(id, false)}
            onCancelJob={(id) => void handleCancelJob(id)}
            onDeleteJob={(id) => void handleDeleteJob(id)}
            onClearFinished={() => void handleClearFinished()}
            onStartSafeJob={(a, p) => void launchJob(a, p, false)}
            onRequestConfirm={setConfirmReq}
            onInspectGallery={(items, index) => setLightbox({ items, index })}
            onToast={addToast}
          />
        )}
        </div>

        {showInspector && (
          <RightInspector
            overview={overview}
            onNavigate={setActiveView}
            onSelectStage={handleSelectStage}
            onInspectGallery={(items, index) => setLightbox({ items, index })}
            onRunSyncDryRun={() => {
              setActiveView("deploy");
              void launchJob("sync_310_dry_run", {});
            }}
            onToast={addToast}
          />
        )}
      </div>

      <CommandPalette
        open={paletteOpen}
        overview={overview}
        onClose={() => setPaletteOpen(false)}
        onNavigate={setActiveView}
        onSelectRun={handleSelectRun}
        onSelectStage={handleSelectStage}
        onStartSafeJob={(a, p) => void launchJob(a, p, false)}
        onToggleTheme={toggleTheme}
        onOpenShortcuts={() => setShortcutsOpen(true)}
      />

      <ShortcutsModal open={shortcutsOpen} onClose={() => setShortcutsOpen(false)} />

      <SafetyConfirmModal
        request={confirmReq}
        onCancel={() => setConfirmReq(null)}
        onConfirm={() => {
          if (!confirmReq) return;
          const req = confirmReq;
          setConfirmReq(null);
          void launchJob(req.action, req.params, true);
        }}
      />

      <ImageLightbox
        items={lightbox?.items || []}
        index={lightbox?.index ?? null}
        onChangeIndex={(next) => setLightbox((cur) => (cur ? { ...cur, index: next } : null))}
        onClose={() => setLightbox(null)}
        onToast={addToast}
      />

      <ToastStack toasts={toasts} onDismiss={dismissToast} />
    </div>
  );
}

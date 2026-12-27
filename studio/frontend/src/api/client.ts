import type { Dataset20DStats, JobSummary, OverviewPayload } from "../types";

const isTauri =
  typeof window !== "undefined" &&
  ("__TAURI_INTERNALS__" in window ||
    window.location.protocol === "tauri:" ||
    window.location.hostname === "tauri.localhost");

export const API_BASE = isTauri ? "http://127.0.0.1:8765" : "";

export function artifactUrl(urlOrRel: string): string {
  if (!urlOrRel) return "";
  if (urlOrRel.startsWith("http")) return urlOrRel;
  if (urlOrRel.startsWith("/api/")) return `${API_BASE}${urlOrRel}`;
  return `${API_BASE}/api/artifact?path=${encodeURIComponent(urlOrRel)}`;
}

export async function fetchOverview(): Promise<OverviewPayload> {
  const res = await fetch(`${API_BASE}/api/overview`, { cache: "no-store" });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return (await res.json()) as OverviewPayload;
}

export async function fetchDataset20DStats(datasetPath: string): Promise<Dataset20DStats> {
  const res = await fetch(
    `${API_BASE}/api/dataset-stats?path=${encodeURIComponent(datasetPath)}`,
    { cache: "no-store" }
  );
  const raw = await res.text();
  let data: { stats?: Dataset20DStats; error?: string } = {};
  try {
    data = JSON.parse(raw) as { stats?: Dataset20DStats; error?: string };
  } catch {
    if (!res.ok) {
      throw new Error(raw.trim() || `HTTP ${res.status}`);
    }
  }
  if (!res.ok || !data.stats) {
    throw new Error(data.error || raw.trim() || `HTTP ${res.status}`);
  }
  return data.stats;
}

export async function startJob(
  action: string,
  params: Record<string, unknown> = {},
  confirmed = false
): Promise<JobSummary> {
  const res = await fetch(`${API_BASE}/api/jobs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action, params, confirmed }),
  });
  const raw = await res.text();
  let data: { job?: JobSummary; error?: string } = {};
  try {
    data = JSON.parse(raw) as { job?: JobSummary; error?: string };
  } catch {
    if (!res.ok) {
      throw new Error(raw.trim() || `启动任务失败 (HTTP ${res.status})`);
    }
  }
  if (!res.ok || !data.job) {
    throw new Error(data.error || raw.trim() || `启动任务失败 (HTTP ${res.status})`);
  }
  return data.job;
}

export async function fetchJob(jobId: string): Promise<JobSummary> {
  const res = await fetch(`${API_BASE}/api/jobs/${jobId}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const data = (await res.json()) as { job: JobSummary };
  return data.job;
}

export async function cancelJob(jobId: string): Promise<boolean> {
  const res = await fetch(`${API_BASE}/api/jobs/${jobId}/cancel`, {
    method: "POST",
  });
  if (!res.ok) return false;
  const data = (await res.json()) as { cancelled?: boolean };
  return Boolean(data.cancelled);
}

export async function deleteJob(jobId: string): Promise<boolean> {
  const res = await fetch(`${API_BASE}/api/jobs/${jobId}`, {
    method: "DELETE",
  });
  if (!res.ok) return false;
  const data = (await res.json()) as { deleted?: boolean };
  return Boolean(data.deleted);
}

export async function clearFinishedJobs(): Promise<number> {
  const res = await fetch(`${API_BASE}/api/jobs/clear`, {
    method: "POST",
  });
  if (!res.ok) return 0;
  const data = (await res.json()) as { removed?: number };
  return Number(data.removed || 0);
}

export function streamJob(
  jobId: string,
  handlers: {
    onInit?: (job: JobSummary) => void;
    onLog?: (line: string) => void;
    onDone?: (job: JobSummary) => void;
    onError?: () => void;
  }
): () => void {
  const es = new EventSource(`${API_BASE}/api/jobs/${jobId}/stream`);
  es.onmessage = (ev) => {
    try {
      const msg = JSON.parse(ev.data) as {
        type: string;
        job?: JobSummary;
        line?: string;
      };
      if (msg.type === "init" && msg.job) handlers.onInit?.(msg.job);
      else if (msg.type === "log" && typeof msg.line === "string") handlers.onLog?.(msg.line);
      else if (msg.type === "done" && msg.job) {
        handlers.onDone?.(msg.job);
        es.close();
      }
    } catch {
      // ignore malformed frame
    }
  };
  es.onerror = () => {
    handlers.onError?.();
    es.close();
  };
  return () => es.close();
}

export async function copyToClipboard(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(ta);
      return ok;
    } catch {
      return false;
    }
  }
}

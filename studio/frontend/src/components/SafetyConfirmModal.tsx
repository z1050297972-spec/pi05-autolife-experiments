import { AlertTriangle, ShieldAlert } from "lucide-react";
import { useEffect, useRef } from "react";
import type { ConfirmRequest } from "../types";

interface Props {
  request: ConfirmRequest | null;
  onCancel: () => void;
  onConfirm: () => void;
}

export function SafetyConfirmModal({ request, onCancel, onConfirm }: Props) {
  const cancelBtnRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!request) return;
    const timer = window.setTimeout(() => cancelBtnRef.current?.focus(), 15);
    return () => window.clearTimeout(timer);
  }, [request]);

  useEffect(() => {
    if (!request) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onCancel();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [request, onCancel]);

  if (!request) return null;

  return (
    <div className="modal-backdrop" onClick={onCancel}>
      <div className="modal-panel" onClick={(e) => e.stopPropagation()} role="dialog" aria-modal="true">
        <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 10 }}>
          <div
            style={{
              width: 34,
              height: 34,
              borderRadius: 10,
              background: "var(--danger-soft)",
              color: "var(--danger)",
              display: "inline-flex",
              alignItems: "center",
              justifyContent: "center",
            }}
          >
            <ShieldAlert size={18} />
          </div>
          <div>
            <h3 style={{ margin: 0, fontSize: 15.5, fontWeight: 600 }}>{request.title}</h3>
            <span style={{ fontSize: 12, color: "var(--text-muted)" }}>安全门禁二次确认 (Esc 取消)</span>
          </div>
        </div>

        <p style={{ margin: "0 0 14px", fontSize: 13, color: "var(--text-secondary)" }}>
          {request.description}
        </p>

        <div
          style={{
            background: "var(--bg-subtle)",
            border: "1px solid var(--border-hairline)",
            borderRadius: 10,
            padding: "10px 12px",
            marginBottom: 18,
            display: "flex",
            flexDirection: "column",
            gap: 6,
          }}
        >
          {request.checks.map((c, idx) => (
            <div key={idx} style={{ display: "flex", alignItems: "flex-start", gap: 7, fontSize: 12 }}>
              <AlertTriangle size={13} color="var(--amber)" style={{ marginTop: 2, flexShrink: 0 }} />
              <span>{c}</span>
            </div>
          ))}
        </div>

        <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
          <button ref={cancelBtnRef} className="btn" onClick={onCancel}>
            取消
          </button>
          <button className="btn btn-danger" onClick={onConfirm}>
            {request.dangerLabel}
          </button>
        </div>
      </div>
    </div>
  );
}

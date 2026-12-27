import { AlertCircle, CheckCircle2, Info, X } from "lucide-react";
import type { ToastItem } from "../types";

interface Props {
  toasts: ToastItem[];
  onDismiss: (id: string) => void;
}

export function ToastStack({ toasts, onDismiss }: Props) {
  if (toasts.length === 0) return null;

  return (
    <div className="toast-stack" role="status" aria-live="polite">
      {toasts.map((t) => (
        <div key={t.id} className={`toast-item toast-${t.kind}`}>
          {t.kind === "success" ? (
            <CheckCircle2 size={14} color="var(--sage)" style={{ flexShrink: 0 }} />
          ) : t.kind === "error" || t.kind === "warn" ? (
            <AlertCircle
              size={14}
              color={t.kind === "error" ? "var(--danger)" : "var(--amber)"}
              style={{ flexShrink: 0 }}
            />
          ) : (
            <Info size={14} color="var(--accent)" style={{ flexShrink: 0 }} />
          )}
          <span className="toast-msg">{t.message}</span>
          <button
            className="toast-close"
            onClick={() => onDismiss(t.id)}
            aria-label="关闭提示"
          >
            <X size={12} />
          </button>
        </div>
      ))}
    </div>
  );
}

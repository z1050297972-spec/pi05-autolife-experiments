import { ChevronLeft, ChevronRight, Copy, Maximize2, Minimize2, X } from "lucide-react";
import { useEffect, useState } from "react";
import { copyToClipboard } from "../api/client";
import type { LightboxItem } from "../types";

interface Props {
  items: LightboxItem[];
  index: number | null;
  onChangeIndex: (next: number) => void;
  onClose: () => void;
  onToast: (kind: "info" | "success" | "warn" | "error", msg: string) => void;
}

export function ImageLightbox({
  items,
  index,
  onChangeIndex,
  onClose,
  onToast,
}: Props) {
  const [zoomed, setZoomed] = useState(false);

  const active = index !== null && items[index] ? items[index] : null;
  const hasPrev = index !== null && index > 0;
  const hasNext = index !== null && index < items.length - 1;

  useEffect(() => {
    setZoomed(false);
  }, [index]);

  useEffect(() => {
    if (!active || index === null) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
      else if (e.key === "ArrowLeft" && index > 0) onChangeIndex(index - 1);
      else if (e.key === "ArrowRight" && index < items.length - 1) onChangeIndex(index + 1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [active, index, items.length, onChangeIndex, onClose]);

  if (!active || index === null) return null;

  const handleCopyPath = async () => {
    const val = active.relPath || active.title;
    const ok = await copyToClipboard(val);
    onToast(ok ? "success" : "error", ok ? `已复制路径：${val}` : "复制失败");
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="lightbox-panel" onClick={(e) => e.stopPropagation()}>
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 12,
            padding: "0 4px",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0 }}>
            <span className="mono" style={{ fontSize: 12.5, fontWeight: 500, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
              {active.title}
            </span>
            {items.length > 1 && (
              <span className="meta-chip mono">
                {index + 1} / {items.length}
              </span>
            )}
          </div>

          <div style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
            {items.length > 1 && (
              <>
                <button
                  className="icon-btn"
                  disabled={!hasPrev}
                  onClick={() => hasPrev && onChangeIndex(index - 1)}
                  title="上一张 (←)"
                >
                  <ChevronLeft size={16} />
                </button>
                <button
                  className="icon-btn"
                  disabled={!hasNext}
                  onClick={() => hasNext && onChangeIndex(index + 1)}
                  title="下一张 (→)"
                >
                  <ChevronRight size={16} />
                </button>
              </>
            )}
            <button
              className="icon-btn"
              onClick={() => setZoomed((z) => !z)}
              title={zoomed ? "适应窗口" : "100% 原图缩放"}
            >
              {zoomed ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
            </button>
            <button className="icon-btn" onClick={() => void handleCopyPath()} title="复制路径">
              <Copy size={14} />
            </button>
            <button className="icon-btn" onClick={onClose} title="关闭 (Esc)">
              <X size={16} />
            </button>
          </div>
        </div>

        <div className={`lightbox-viewport ${zoomed ? "zoomed" : ""}`}>
          <img
            src={active.url}
            alt={active.title}
            onClick={() => setZoomed((z) => !z)}
            style={{ cursor: zoomed ? "zoom-out" : "zoom-in" }}
          />
        </div>
      </div>
    </div>
  );
}

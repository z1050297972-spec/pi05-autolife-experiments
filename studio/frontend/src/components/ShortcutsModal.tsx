import { Keyboard, X } from "lucide-react";
import { useEffect } from "react";

interface Props {
  open: boolean;
  onClose: () => void;
}

const SHORTCUTS = [
  { keys: ["⌘ / Ctrl", "K"], desc: "打开全局快捷命令与实验直达面板" },
  { keys: ["Alt", "1 … 5"], desc: "秒切 5 大流水线工作台（数据 / 标定 / 微调 / 门禁 / 部署）" },
  { keys: ["⌘ / Ctrl", "B"], desc: "折叠 / 展开左侧流水线导航栏" },
  { keys: ["⌘ / Ctrl", "I"], desc: "折叠 / 展开右侧契约与 310 检查器" },
  { keys: ["⌘ / Ctrl", "Shift", "L"], desc: "切换 Anthropic 暖羊皮纸浅色 / 暖曜石深色主题" },
  { keys: ["←", "→"], desc: "图集灯箱内快速前后翻页" },
  { keys: ["?"], desc: "随时呼出本快捷键速查卡" },
  { keys: ["Esc"], desc: "关闭当前弹窗、灯箱或斜杠菜单" },
];

export function ShortcutsModal({ open, onClose }: Props) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" || e.key === "?") {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-panel" onClick={(e) => e.stopPropagation()} role="dialog" aria-modal="true">
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 14 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 9 }}>
            <span className="brand-mark">
              <Keyboard size={14} />
            </span>
            <div>
              <h3 style={{ margin: 0, fontSize: 15, fontWeight: 600 }}>键盘优先快捷操作</h3>
              <span style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                π0.5 AutoLife Studio Desktop 交互规范
              </span>
            </div>
          </div>
          <button className="icon-btn" onClick={onClose} aria-label="关闭">
            <X size={15} />
          </button>
        </div>

        <div className="kv-list">
          {SHORTCUTS.map((s, idx) => (
            <div key={idx} className="kv-row" style={{ padding: "8px 0" }}>
              <span style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>{s.desc}</span>
              <span style={{ display: "inline-flex", gap: 4, flexShrink: 0 }}>
                {s.keys.map((k) => (
                  <kbd key={k} className="kbd-cap mono">
                    {k}
                  </kbd>
                ))}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

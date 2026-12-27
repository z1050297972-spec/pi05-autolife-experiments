import { Play, Search, ShieldCheck, Terminal, X } from "lucide-react";
import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import type { NavView, OverviewPayload } from "../types";

interface CommandEntry {
  id: string;
  group: string;
  label: string;
  subtitle: string;
  keywords: string;
  kind: "nav" | "action";
  run: () => void;
}

interface Props {
  open: boolean;
  overview: OverviewPayload;
  onClose: () => void;
  onNavigate: (view: NavView) => void;
  onSelectRun: (runId: string) => void;
  onSelectStage: (stageId: string) => void;
  onStartSafeJob: (action: string, params?: Record<string, unknown>) => void;
  onToggleTheme: () => void;
  onOpenShortcuts: () => void;
}

export function CommandPalette({
  open,
  overview,
  onClose,
  onNavigate,
  onSelectRun,
  onSelectStage,
  onStartSafeJob,
  onToggleTheme,
  onOpenShortcuts,
}: Props) {
  const [query, setQuery] = useState("");
  const [activeIdx, setActiveIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const rowRefs = useRef<Record<number, HTMLButtonElement | null>>({});

  useEffect(() => {
    if (open) {
      setQuery("");
      setActiveIdx(0);
      window.setTimeout(() => inputRef.current?.focus(), 20);
    }
  }, [open]);

  const commands = useMemo<CommandEntry[]>(() => {
    const lerobotFirst = overview.datasets.find((d) => d.kind === "lerobot_pi05");
    const list: CommandEntry[] = [
      {
        id: "act-dry-run",
        group: "高频安全执行",
        label: "运行零 GPU 端到端预检 (--dry-run-check)",
        subtitle: lerobotFirst ? lerobotFirst.name : "请先在微调页选择数据集",
        keywords: "dry run check preflight 预检 0gpu train",
        kind: "action",
        run: () => {
          onNavigate("training");
          if (lerobotFirst) {
            onStartSafeJob("train_dry_run", { dataset_root: lerobotFirst.path });
          }
        },
      },
      {
        id: "act-sync-dry",
        group: "高频安全执行",
        label: "预演 AutoLife 310 机载白名单同步 (--dry-run)",
        subtitle: "bash scripts/sync_to_310.sh --dry-run",
        keywords: "sync 310 robot dry-run 同步 预演",
        kind: "action",
        run: () => {
          onNavigate("deploy");
          onStartSafeJob("sync_310_dry_run", {});
        },
      },
      {
        id: "act-c1-mock",
        group: "高频安全执行",
        label: "运行 C1 机载安全围栏 Mock 7 项验收",
        subtitle: "robot_safety/dry_run_cli.py --mode mock --steps 20",
        keywords: "safety mock c1 estop 安全 围栏",
        kind: "action",
        run: () => {
          onNavigate("verification");
          onStartSafeJob("robot_safety_mock", { steps: 20 });
        },
      },
      {
        id: "act-e2e",
        group: "高频安全执行",
        label: "运行 Stage 1→5 7-DOF 闭环仿真回放",
        subtitle: "verification/e2e_sim/playback.py",
        keywords: "e2e playback stage5 rerun 仿真 回放",
        kind: "action",
        run: () => {
          onNavigate("verification");
          onStartSafeJob("e2e_playback", {});
        },
      },
      {
        id: "act-pytest",
        group: "高频安全执行",
        label: `运行全仓 ${overview.test_modules.length} 模块自动化单测 (pytest)`,
        subtitle: "bash scripts/run_tests.sh",
        keywords: "pytest test 单测 回归",
        kind: "action",
        run: () => onStartSafeJob("pytest", { module: "all" }),
      },
      {
        id: "act-emb-mock",
        group: "高频安全执行",
        label: "运行固定双腕安全执行器 Mock",
        subtitle: "python -m robot_posture.ros2_prepare_cli --ros2-mode mock",
        keywords: "embodiment ros2 prepare posture 初姿 标定",
        kind: "action",
        run: () => {
          onNavigate("calibration");
          onStartSafeJob("embodiment_prepare_mock", {});
        },
      },
      {
        id: "nav-data",
        group: "切换工作台视图",
        label: "数据与对齐 (raw_sync / umi_strip)",
        subtitle: `${overview.datasets.length} 个本地数据集`,
        keywords: "data dataset raw_sync umi 数据 清洗",
        kind: "nav",
        run: () => onNavigate("data"),
      },
      {
        id: "nav-cal",
        group: "切换工作台视图",
        label: "标定与对账 (live_ba / urdf_cad / 三关探针)",
        subtitle: "config/{virtual_camera,gripper_mapping,robot_posture}.yaml & live_probe_cli",
        keywords: "calibration camera gripper 标定 相机 探针",
        kind: "nav",
        run: () => onNavigate("calibration"),
      },
      {
        id: "nav-train",
        group: "切换工作台视图",
        label: "方案 A/B π0.5 微调",
        subtitle: `${overview.training.runs.length} 条实验记录`,
        keywords: "train loss scheme 微调 训练",
        kind: "nav",
        run: () => onNavigate("training"),
      },
      {
        id: "nav-ver",
        group: "切换工作台视图",
        label: "门禁与仿真 (Stage 1–5 & E2E)",
        subtitle: `${overview.verification.stages.length} 项门禁报告`,
        keywords: "verification audit stage 门禁 审计 仿真",
        kind: "nav",
        run: () => onNavigate("verification"),
      },
      {
        id: "nav-dep",
        group: "切换工作台视图",
        label: "双端推理部署 (3090 ⇄ AutoLife 310)",
        subtitle: "config/workstation_pi05.yaml & config/robot_autolife_umi_ego.yaml",
        keywords: "deploy inference server client 310 部署 推理",
        kind: "nav",
        run: () => onNavigate("deploy"),
      },
      {
        id: "sys-theme",
        group: "偏好与帮助",
        label: "切换浅色 / 深色主题 (Warm Parchment ↔ Warm Obsidian)",
        subtitle: "快捷键 ⌘⇧L / Ctrl+Shift+L",
        keywords: "theme dark light 深色 浅色 夜间 主题",
        kind: "nav",
        run: () => onToggleTheme(),
      },
      {
        id: "sys-shortcuts",
        group: "偏好与帮助",
        label: "查看全局键盘快捷键速查卡",
        subtitle: "快捷键 ?",
        keywords: "keyboard shortcuts help 快捷键 帮助",
        kind: "nav",
        run: () => onOpenShortcuts(),
      },
    ];

    for (const r of overview.training.runs.slice(0, 6)) {
      list.push({
        id: `run-${r.id}`,
        group: "直达训练实验",
        label: r.id,
        subtitle: `step ${r.latest_step}/${r.total_steps} · loss ${r.latest_loss?.toFixed(4) ?? "—"} · ${r.checkpoints.length} ckpts`,
        keywords: `run train ${r.id}`,
        kind: "nav",
        run: () => onSelectRun(r.id),
      });
    }

    for (const s of overview.verification.stages) {
      list.push({
        id: `stage-${s.id}`,
        group: "直达门禁报告",
        label: s.title,
        subtitle: `状态: ${s.status}`,
        keywords: `stage audit ${s.id} ${s.title}`,
        kind: "nav",
        run: () => onSelectStage(s.id),
      });
    }
    return list;
  }, [overview, onNavigate, onSelectRun, onSelectStage, onStartSafeJob, onToggleTheme, onOpenShortcuts]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return commands.slice(0, 14);
    return commands.filter(
      (c) =>
        c.label.toLowerCase().includes(q) ||
        c.subtitle.toLowerCase().includes(q) ||
        c.keywords.toLowerCase().includes(q)
    );
  }, [commands, query]);

  const safeActiveIdx = Math.min(activeIdx, Math.max(0, filtered.length - 1));

  useEffect(() => {
    setActiveIdx(0);
  }, [query]);

  useEffect(() => {
    if (!open) return;
    rowRefs.current[safeActiveIdx]?.scrollIntoView({ block: "nearest" });
  }, [open, safeActiveIdx]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        setActiveIdx((i) => Math.min(Math.max(0, filtered.length - 1), i + 1));
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        setActiveIdx((i) => Math.max(0, i - 1));
      } else if (e.key === "Enter" && !e.isComposing && e.keyCode !== 229 && filtered[safeActiveIdx]) {
        e.preventDefault();
        filtered[safeActiveIdx].run();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, filtered, safeActiveIdx, onClose]);

  if (!open) return null;

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="palette-panel" onClick={(e) => e.stopPropagation()}>
        <div className="palette-search">
          <Search size={15} color="var(--text-muted)" />
          <input
            ref={inputRef}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="搜索指令、切换模块、直达实验或 Stage 门禁... (↑↓ 选择，Enter 执行，Esc 关闭)"
          />
          <button className="icon-btn" onClick={onClose} aria-label="关闭命令面板">
            <X size={14} />
          </button>
        </div>

        <div className="palette-list">
          {filtered.length === 0 ? (
            <div style={{ padding: 24, textAlign: "center", color: "var(--text-muted)", fontSize: 12.5 }}>
              没有匹配的命令或实验记录
            </div>
          ) : (
            filtered.map((item, idx) => {
              const showGroup = idx === 0 || filtered[idx - 1].group !== item.group;
              return (
                <Fragment key={item.id}>
                  {showGroup && <div className="palette-group-header">{item.group}</div>}
                  <button
                    ref={(el) => {
                      rowRefs.current[idx] = el;
                    }}
                    className={`palette-row ${idx === safeActiveIdx ? "active" : ""}`}
                    onMouseEnter={() => setActiveIdx(idx)}
                    onClick={() => {
                      item.run();
                      onClose();
                    }}
                  >
                    <span className="palette-icon">
                      {item.kind === "action" ? (
                        <Play size={12} color="var(--accent)" />
                      ) : item.group.includes("门禁") ? (
                        <ShieldCheck size={13} color="var(--sage)" />
                      ) : (
                        <Terminal size={13} color="var(--text-muted)" />
                      )}
                    </span>
                    <span className="palette-text">
                      <span className="palette-label">{item.label}</span>
                      <span className="palette-sub mono">{item.subtitle}</span>
                    </span>
                    <span className="palette-kbd">↵</span>
                  </button>
                </Fragment>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}

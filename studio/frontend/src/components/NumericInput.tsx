import { useEffect, useState } from "react";
import { commitNumericDraft } from "../domain/roboticsMath";

interface Props {
  value: number;
  min: number;
  max: number;
  step?: number;
  integer?: boolean;
  width?: number;
  title?: string;
  onChange: (val: number) => void;
}

export function NumericInput({
  value,
  min,
  max,
  step = 1,
  integer = true,
  width = 68,
  title,
  onChange,
}: Props) {
  const [draft, setDraft] = useState<string>(String(value));
  const [focused, setFocused] = useState(false);

  useEffect(() => {
    if (!focused) {
      setDraft(String(value));
    }
  }, [value, focused]);

  const trimmed = draft.trim();
  const parsed = Number(trimmed);
  const isInvalid =
    trimmed === "" ||
    !Number.isFinite(parsed) ||
    (integer && !Number.isInteger(parsed)) ||
    parsed < min ||
    parsed > max;

  const commit = () => {
    const cleanNum = Number(commitNumericDraft(draft, value, min, max, integer).toFixed(6));
    setDraft(String(cleanNum));
    if (cleanNum !== value) onChange(cleanNum);
  };

  const stepValue = (delta: number) => {
    const base = !isInvalid ? parsed : value;
    const rawNext = Number((base + delta).toFixed(6));
    const next = Number(commitNumericDraft(String(rawNext), value, min, max, integer).toFixed(6));
    setDraft(String(next));
    onChange(next);
  };

  return (
    <input
      type="text"
      inputMode={integer ? "numeric" : "decimal"}
      className={`chip-input mono ${isInvalid ? "chip-input-invalid" : ""}`}
      style={{ width }}
      value={draft}
      title={title ? `${title} (${min}–${max})` : `有效范围: ${min}–${max}`}
      onFocus={() => setFocused(true)}
      onBlur={() => {
        setFocused(false);
        commit();
      }}
      onChange={(e) => {
        const nextStr = e.target.value;
        setDraft(nextStr);
        const t = nextStr.trim();
        const n = Number(t);
        if (
          t !== "" &&
          Number.isFinite(n) &&
          (!integer || Number.isInteger(n)) &&
          n >= min &&
          n <= max
        ) {
          onChange(Number(n.toFixed(6)));
        }
      }}
      onKeyDown={(e) => {
        if (e.key === "Enter") {
          e.currentTarget.blur();
        } else if (e.key === "ArrowUp") {
          e.preventDefault();
          stepValue(step);
        } else if (e.key === "ArrowDown") {
          e.preventDefault();
          stepValue(-step);
        }
      }}
    />
  );
}

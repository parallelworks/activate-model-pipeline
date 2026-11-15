import { EmptyState, RunStatusIcon, type RunStatusIconStatus, SegmentedControl, StatusLabel } from "@parallelworks/ui";
import type { ReactNode } from "react";
import type { StatusKind } from "../lib/format.ts";

const LOOK: Record<Exclude<StatusKind, "kept">, RunStatusIconStatus> = {
  pending: "pending",
  running: "running",
  done: "completed",
  failed: "failed",
  stopped: "canceled",
  skipped: "skipped",
};

/** A status icon in the look of a run's. A kept stage has none of a run's looks, so it has no icon. */
export function StatusIcon({ kind, label }: { kind: StatusKind; label: string }) {
  if (kind === "kept") return null;
  return <RunStatusIcon status={LOOK[kind]} label={label} />;
}

/** A status as an icon and its name; a kept stage shows an unlit lamp. */
export function Status({ kind, children }: { kind: StatusKind; children: string }) {
  if (kind === "kept") return <StatusLabel off>{children}</StatusLabel>;
  return <StatusLabel icon={<StatusIcon kind={kind} label={children} />}>{children}</StatusLabel>;
}

export type ChartView = "chart" | "table";

/** The switch between a chart and the table of the same values. */
export function ViewSwitch({ name, value, onChange }: { name: string; value: ChartView; onChange: (v: ChartView) => void }) {
  return (
    <SegmentedControl
      label={`${name}: chart or table`}
      size="sm"
      options={[
        { value: "chart", label: "Chart" },
        { value: "table", label: "Table" },
      ]}
      value={value}
      onValueChange={onChange}
    />
  );
}

/** A line that stands in for a panel's content while there is none. */
export function Empty({ children }: { children: ReactNode }) {
  return <EmptyState variant="bare" title={children} />;
}

/** The surface of a chart's own tooltip, as the package's tooltip content draws its own. */
export const TOOLTIP_SURFACE =
  "rounded-md border border-(--theme-border) bg-(--theme-panel-bg) p-3 text-xs text-(--theme-app) shadow-lg";

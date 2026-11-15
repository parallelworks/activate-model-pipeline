import { ChartTooltipBeside, Section, Table } from "@parallelworks/ui";
import { type PointerEvent, type ReactNode, useMemo, useState } from "react";
import { dur, num, pct } from "../lib/format.ts";
import { decade, logAxis } from "../lib/scale.ts";
import type { Decision, Heretic, Trial } from "../lib/types.ts";
import { NEUTRAL, weightsColor } from "../series.ts";
import { useWidth } from "../useSize.ts";
import { type ChartView, Empty, TOOLTIP_SURFACE, ViewSwitch } from "./shared.tsx";

const HEIGHT = 300;
const M = { l: 52, r: 18, t: 14, b: 44 };
const SURFACE = "var(--theme-panel-bg)";
const INK = "var(--theme-app)";
/** The search makes the abliterated weights, so its marks are drawn in their color. */
const COLOR = weightsColor("abliterated");

interface Marks {
  pareto: Set<number>;
  rejected: Set<number>;
  chosen: number | null;
  total: number;
}

function tags(t: Trial, marks: Marks): string[] {
  return [
    marks.pareto.has(t.trial) && "Pareto front",
    t.trial === marks.chosen && "exported",
    marks.rejected.has(t.trial) && "rejected by the gate",
  ].filter((x): x is string => Boolean(x));
}

function refusals(t: Trial, total: number, separator: string): string {
  return t.refusal_count != null ? `${t.refusal_count}${separator}${total}` : pct(t.refusals, 1);
}

function layers(t: Trial): string {
  const p = t.parameters;
  return p && p["start_layer_index"] !== undefined ? `${String(p["start_layer_index"])} to ${String(p["end_layer_index"])}` : "–";
}

type Placed = { text: string; x: number; y: number; anchor: "start" | "end" };

// The label of the exported trial goes to the corner beside its point that covers the fewest other
// points and stays inside the plot. Corners are tried above first, then below.
function placeLabel(
  text: string,
  at: { cx: number; cy: number },
  points: { cx: number; cy: number }[],
  plot: { left: number; right: number; top: number; bottom: number },
): Placed {
  const w = text.length * 6.5;
  const h = 14;
  const corners = [
    { dx: 14, dy: -10, anchor: "start" as const },
    { dx: -14, dy: -10, anchor: "end" as const },
    { dx: 14, dy: 20, anchor: "start" as const },
    { dx: -14, dy: 20, anchor: "end" as const },
  ];
  let best: Placed | null = null;
  let least = Infinity;
  for (const c of corners) {
    const x = at.cx + c.dx;
    const y = at.cy + c.dy;
    const x0 = c.anchor === "start" ? x : x - w;
    const outside = x0 < plot.left || x0 + w > plot.right || y - h < plot.top || y > plot.bottom;
    const covered = points.filter((p) => p.cx > x0 - 6 && p.cx < x0 + w + 6 && p.cy > y - h - 6 && p.cy < y + 6).length;
    const cost = covered + (outside ? 100 : 0);
    if (cost < least) {
      least = cost;
      best = { text, x, y, anchor: c.anchor };
    }
  }
  return best as Placed;
}

function Key({ mark, children }: { mark: ReactNode; children: string }) {
  return (
    <span className="inline-flex items-center gap-1.5">
      <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
        {mark}
      </svg>
      {children}
    </span>
  );
}

/** The key to the chart's four marks. The package's legend draws one swatch shape, so this is our own. */
function Legend({ marks }: { marks: Marks }) {
  return (
    <div className="mb-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-(--theme-muted-text-color)">
      <Key mark={<circle cx="8" cy="8" r="4" style={{ fill: NEUTRAL }} />}>Trial</Key>
      <Key
        mark={
          <>
            <line x1="0" x2="16" y1="8" y2="8" style={{ stroke: COLOR }} strokeWidth="1.5" />
            <circle cx="8" cy="8" r="5" style={{ fill: COLOR }} />
          </>
        }
      >
        Pareto front
      </Key>
      {marks.chosen !== null && (
        <Key
          mark={
            <>
              <circle cx="8" cy="8" r="7" fill="none" style={{ stroke: COLOR }} strokeWidth="1.5" />
              <circle cx="8" cy="8" r="4" style={{ fill: COLOR }} />
            </>
          }
        >
          Exported trial
        </Key>
      )}
      {marks.rejected.size > 0 && (
        <Key mark={<path d="M3 3 L13 13 M13 3 L3 13" fill="none" style={{ stroke: INK }} strokeWidth="2" />}>
          Rejected by the gate
        </Key>
      )}
    </div>
  );
}

function Scatter({ h, trials, marks }: { h: Heretic; trials: Trial[]; marks: Marks }) {
  const [ref, measured] = useWidth<HTMLDivElement>();
  const [hovered, setHovered] = useState<number | null>(null);
  const width = Math.max(320, measured);
  const pw = width - M.l - M.r;
  const ph = HEIGHT - M.t - M.b;
  const { total, pareto, rejected, chosen } = marks;

  const axis = useMemo(() => logAxis(trials.map((t) => t.kl)), [trials]);
  const x = (kl: number) => M.l + (pw * (Math.log10(Math.max(kl, 1e-3)) - axis.lo)) / Math.max(1, axis.hi - axis.lo);
  const y = (share: number) => M.t + ph * (1 - share);

  // Trials off the front are drawn first and the exported trial last, so the marks that matter stay on top.
  const points = [...trials]
    .sort(
      (a, b) =>
        Number(pareto.has(a.trial)) - Number(pareto.has(b.trial)) || Number(a.trial === chosen) - Number(b.trial === chosen),
    )
    .map((t) => ({ t, cx: x(t.kl), cy: y(t.refusals) }));
  const front = points.filter((p) => pareto.has(p.t.trial)).sort((a, b) => a.cx - b.cx);
  const at = points.find((p) => p.t.trial === hovered) ?? null;

  function onMove(event: PointerEvent<SVGSVGElement>) {
    const box = event.currentTarget.getBoundingClientRect();
    const mx = event.clientX - box.left;
    const my = event.clientY - box.top;
    let best: number | null = null;
    let nearest = 28 * 28;
    for (const p of points) {
      const d = (p.cx - mx) ** 2 + (p.cy - my) ** 2;
      if (d < nearest) {
        nearest = d;
        best = p.t.trial;
      }
    }
    setHovered(best);
  }

  const middle = M.t + ph / 2;
  const names = at ? tags(at.t, marks) : [];
  const exported = points.find((p) => p.t.trial === chosen);
  const label = exported
    ? placeLabel(`trial ${exported.t.trial}`, exported, points, { left: M.l, right: width - M.r, top: M.t, bottom: M.t + ph })
    : null;
  return (
    <div ref={ref} className="relative">
      <svg
        className="chart block"
        width={width}
        height={HEIGHT}
        viewBox={`0 0 ${width} ${HEIGHT}`}
        role="img"
        aria-label="Scatter of Heretic trials: refusals against KL divergence"
        onPointerMove={onMove}
        onPointerLeave={() => setHovered(null)}
      >
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}>
            <line className="grid" x1={M.l} x2={width - M.r} y1={y(v)} y2={y(v)} />
            <text x={M.l - 8} y={y(v) + 4} textAnchor="end">
              {Math.round(v * total)}
            </text>
          </g>
        ))}
        {axis.exponents.map((e) => (
          <g key={e}>
            <line className="grid" x1={x(10 ** e)} x2={x(10 ** e)} y1={M.t} y2={M.t + ph} />
            <text x={x(10 ** e)} y={M.t + ph + 16} textAnchor="middle">
              {decade(e)}
            </text>
          </g>
        ))}
        <line className="axis" x1={M.l} x2={width - M.r} y1={M.t + ph} y2={M.t + ph} />
        <text className="axis-title" x={M.l + pw / 2} y={HEIGHT - 6} textAnchor="middle">
          KL divergence from the unedited model (log scale)
        </text>
        <text className="axis-title" x={14} y={middle} textAnchor="middle" transform={`rotate(-90 14 ${middle})`}>
          {`Refusals (of ${total})`}
        </text>
        {h.ceiling != null && (
          <g>
            <line
              x1={M.l}
              x2={width - M.r}
              y1={y(h.ceiling)}
              y2={y(h.ceiling)}
              style={{ stroke: "var(--theme-muted-text-color)" }}
              strokeWidth="1"
              strokeDasharray="4 3"
            />
            <text x={width - M.r} y={y(h.ceiling) - 5} textAnchor="end">
              {`refusal ceiling ${Math.round(h.ceiling * total)}`}
            </text>
          </g>
        )}
        {front.length > 1 && (
          <polyline
            points={front.map((p) => `${p.cx.toFixed(1)},${p.cy.toFixed(1)}`).join(" ")}
            fill="none"
            style={{ stroke: COLOR }}
            strokeWidth="1.5"
            strokeLinejoin="round"
          />
        )}
        {points.map(({ t, cx, cy }) => {
          const onFront = pareto.has(t.trial);
          const exported = t.trial === chosen;
          return (
            <g key={t.trial}>
              {exported && <circle cx={cx} cy={cy} r="10" fill="none" style={{ stroke: COLOR }} strokeWidth="2" />}
              <circle cx={cx} cy={cy} r={onFront ? 5 : 4} style={{ fill: onFront ? COLOR : NEUTRAL, stroke: SURFACE }} strokeWidth="2" />
              {rejected.has(t.trial) && (
                <path
                  d={`M${cx - 6} ${cy - 6} L${cx + 6} ${cy + 6} M${cx + 6} ${cy - 6} L${cx - 6} ${cy + 6}`}
                  fill="none"
                  style={{ stroke: INK }}
                  strokeWidth="2"
                />
              )}
            </g>
          );
        })}
        {label && (
          <text className="direct-label" x={label.x} y={label.y} textAnchor={label.anchor}>
            {label.text}
          </text>
        )}
        {at && <circle cx={at.cx} cy={at.cy} r="8" fill="none" style={{ stroke: INK }} strokeWidth="1.5" />}
      </svg>
      <ChartTooltipBeside x={at ? at.cx : null} top={at ? Math.max(0, at.cy - 56) : 0} gap={16}>
        {at && (
          <div className={TOOLTIP_SURFACE} role="status">
            <div className="mb-1.5 font-semibold">
              {`Trial ${at.t.trial}`}
              {names.length > 0 && <span className="font-normal text-(--theme-muted-text-color)">{` (${names.join(", ")})`}</span>}
            </div>
            <dl className="m-0 grid grid-cols-[auto_auto] gap-x-4 gap-y-1">
              {[
                ["Refusals", refusals(at.t, total, " of ")],
                ["KL divergence", num(at.t.kl)],
                ["Layers", layers(at.t)],
                ["Time", dur(at.t.seconds)],
              ].map(([name, value]) => (
                <div key={name} className="contents">
                  <dt className="text-(--theme-muted-text-color)">{name}</dt>
                  <dd className="m-0 text-right tabular-nums">{value}</dd>
                </div>
              ))}
            </dl>
          </div>
        )}
      </ChartTooltipBeside>
    </div>
  );
}

function TrialTable({ trials, marks }: { trials: Trial[]; marks: Marks }) {
  return (
    <div className="max-h-80 overflow-auto">
      <Table density="compact" flush caps={false} borderless panel={false}>
        <Table.Header>Trial</Table.Header>
        <Table.Header className="text-right">Refusals</Table.Header>
        <Table.Header className="text-right">KL divergence</Table.Header>
        <Table.Header className="text-right">Layers</Table.Header>
        <Table.Header className="text-right">Seconds</Table.Header>
        <Table.Header>Note</Table.Header>
        {trials.map((t) => (
          <tr key={t.trial}>
            <Table.Item className="tabular-nums">{t.trial}</Table.Item>
            <Table.Item className="text-right tabular-nums">{refusals(t, marks.total, "/")}</Table.Item>
            <Table.Item className="text-right tabular-nums">{num(t.kl)}</Table.Item>
            <Table.Item className="text-right tabular-nums">{layers(t)}</Table.Item>
            <Table.Item className="text-right tabular-nums">{t.seconds ?? ""}</Table.Item>
            <Table.Item wrap className="min-w-28 text-(--theme-muted-text-color)">{tags(t, marks).join(", ")}</Table.Item>
          </tr>
        ))}
      </Table>
    </div>
  );
}

/** The Heretic search: each trial's refusals against its KL divergence, the Pareto front, the
 *  exported trial and the trials the gate turned down, as a chart or as a table of the same values. */
export function HereticSearch({ heretic: h, gate }: { heretic: Heretic; gate: Decision | null | undefined }) {
  const [view, setView] = useState<ChartView>("chart");
  const trials = h.trials ?? [];
  const cleared = gate?.decision === "GO" ? gate.trial : null;
  const marks: Marks = {
    pareto: new Set(h.pareto ?? []),
    rejected: new Set((h.rejected ?? []).filter((t) => t !== cleared)),
    chosen: h.chosen ?? null,
    total: h.prompts || 100,
  };
  const note = h.skipped
    ? undefined
    : "Each point is one trial of the search: an edit of the weights, scored on Heretic's own prompt set. " +
      (h.baseline_refusals ? `The unedited model refuses ${String(h.baseline_refusals).replace("/", " of ")} of them. ` : "") +
      (h.completed
        ? `${h.completed} of ${h.n_trials ?? "?"} trials complete` + (h.seconds_per_trial ? `, ${num(h.seconds_per_trial)} s per trial.` : ".")
        : "");
  const empty = h.skipped || trials.length === 0;
  return (
    <Section
      variant="card"
      collapsible={false}
      title="Refusal edit search (Heretic)"
      description={note}
      actions={empty ? undefined : <ViewSwitch name="Refusal edit search" value={view} onChange={setView} />}
    >
      {empty ? (
        <Empty>{h.skipped ? `No edit was made. ${h.reason ?? ""}` : "The search has not recorded a trial yet."}</Empty>
      ) : view === "chart" ? (
        <>
          <Legend marks={marks} />
          <Scatter h={h} trials={trials} marks={marks} />
        </>
      ) : (
        <TrialTable trials={trials} marks={marks} />
      )}
    </Section>
  );
}

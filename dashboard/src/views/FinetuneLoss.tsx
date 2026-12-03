import { type ChartReading, ChartTooltipFrame, Section, Table } from "@parallelworks/ui";
import { type PointerEvent, useMemo, useState } from "react";
import { num, weightsName } from "../lib/format.ts";
import { niceTicks, valueAxis } from "../lib/scale.ts";
import type { Finetune, LossPoint } from "../lib/types.ts";
import { weightsColor } from "../series.ts";
import { useWidth } from "../useSize.ts";
import { type ChartView, Empty, ViewSwitch } from "./shared.tsx";

const HEIGHT = 300;
const SMALL = 200;
const M = { l: 52, r: 56, t: 14, b: 44 };
const SURFACE = "var(--theme-panel-bg)";
/** The fine-tune makes the fine-tuned weights, so its line is drawn in their color. */
const COLOR = weightsColor("finetuned");

function reading(p: LossPoint): ChartReading {
  return {
    label: `Step ${p.step}`,
    items: [{ key: "loss", name: "Loss", value: p.loss, color: COLOR }],
    formatValue: num,
    total: false,
  };
}

function Line({ f, curve, height }: { f: Finetune; curve: LossPoint[]; height: number }) {
  const [ref, measured] = useWidth<HTMLDivElement>();
  const [hovered, setHovered] = useState<number | null>(null);
  const width = Math.max(320, measured);
  const pw = width - M.l - M.r;
  const ph = height - M.t - M.b;
  const end = curve[curve.length - 1]!;
  const xmax = Math.max(f.max_steps || 0, end.step) || 1;
  const axis = useMemo(() => {
    const losses = curve.map((p) => p.loss);
    return valueAxis(Math.min(...losses), Math.max(...losses));
  }, [curve]);
  const x = (step: number) => M.l + (pw * step) / xmax;
  const y = (loss: number) => M.t + ph * (1 - (loss - axis.lo) / (axis.hi - axis.lo || 1));
  const at = hovered === null ? null : (curve.find((p) => p.step === hovered) ?? null);

  function onMove(event: PointerEvent<SVGSVGElement>) {
    const mx = event.clientX - event.currentTarget.getBoundingClientRect().left;
    let best = curve[0]!;
    for (const p of curve) if (Math.abs(x(p.step) - mx) < Math.abs(x(best.step) - mx)) best = p;
    setHovered(best.step);
  }

  const middle = M.t + ph / 2;
  return (
    <div ref={ref}>
      <ChartTooltipFrame x={at ? x(at.step) : null} reading={at ? reading(at) : null} rest={reading(end)} top={M.t}>
        <svg
          className="chart block"
          width={width}
          height={height}
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label="Line chart of fine-tune training loss by step"
          onPointerMove={onMove}
          onPointerLeave={() => setHovered(null)}
        >
          {axis.ticks.map((v) => (
            <g key={v}>
              <line className="grid" x1={M.l} x2={width - M.r} y1={y(v)} y2={y(v)} />
              <text x={M.l - 8} y={y(v) + 4} textAnchor="end">
                {v.toFixed(axis.places)}
              </text>
            </g>
          ))}
          {niceTicks(0, xmax, 6).map((v) => (
            <text key={v} x={x(v)} y={M.t + ph + 16} textAnchor="middle">
              {v}
            </text>
          ))}
          <line className="axis" x1={M.l} x2={width - M.r} y1={M.t + ph} y2={M.t + ph} />
          <text className="axis-title" x={M.l + pw / 2} y={height - 6} textAnchor="middle">
            Optimizer step
          </text>
          <text className="axis-title" x={14} y={middle} textAnchor="middle" transform={`rotate(-90 14 ${middle})`}>
            Loss
          </text>
          {at && <line className="axis" x1={x(at.step)} x2={x(at.step)} y1={M.t} y2={M.t + ph} />}
          <path
            d={curve.map((p, i) => `${i ? "L" : "M"}${x(p.step).toFixed(1)} ${y(p.loss).toFixed(1)}`).join(" ")}
            fill="none"
            style={{ stroke: COLOR }}
            strokeWidth="2"
            strokeLinejoin="round"
            strokeLinecap="round"
          />
          <circle cx={x(end.step)} cy={y(end.loss)} r="4" style={{ fill: COLOR, stroke: SURFACE }} strokeWidth="2" />
          <text className="direct-label" x={x(end.step) + 9} y={y(end.loss) + 4}>
            {num(end.loss)}
          </text>
          {at && <circle cx={x(at.step)} cy={y(at.loss)} r="5" style={{ fill: COLOR, stroke: SURFACE }} strokeWidth="2" />}
        </svg>
      </ChartTooltipFrame>
    </div>
  );
}

/** The fine-tune's training loss by step, as a chart or as a table of the same values. A loop draws
 *  one small panel per fine-tune, each titled with its name. */
export function FinetuneLoss({
  finetune: f,
  title = "Fine-tune training loss",
  small = false,
  names,
}: {
  finetune: Finetune;
  title?: string;
  small?: boolean;
  names?: Record<string, string>;
}) {
  const [view, setView] = useState<ChartView>("chart");
  const curve = f.loss_curve ?? [];
  const parts: string[] = [];
  if (f.method) parts.push(f.method);
  if (f.base_label) parts.push(`on the ${weightsName(f.base_label, names).toLowerCase()} weights`);
  if (f.rows) parts.push(`${f.rows.toLocaleString()} conversations`);
  if (f.seconds_per_step) parts.push(`${num(f.seconds_per_step)} s per step`);
  const note = (parts.length ? parts.join(", ") + ". " : "") + "Mean training loss over each 10 steps, on answer tokens only.";
  const waiting =
    f.phase === "loading"
      ? "The model is loading."
      : f.phase === "training"
        ? `Step ${f.step ?? 0} of ${f.max_steps ?? "?"}. The first loss is logged at step 10.`
        : "The fine-tune has not logged a loss yet.";
  return (
    <Section
      variant="card"
      collapsible={false}
      title={title}
      description={note}
      actions={curve.length ? <ViewSwitch name={title} value={view} onChange={setView} /> : undefined}
    >
      {curve.length === 0 ? (
        <Empty>{waiting}</Empty>
      ) : view === "chart" ? (
        <Line f={f} curve={curve} height={small ? SMALL : HEIGHT} />
      ) : (
        <div className="max-h-80 overflow-auto">
          <Table density="compact" flush caps={false} borderless panel={false}>
            <Table.Header>Step</Table.Header>
            <Table.Header className="text-right">Loss</Table.Header>
            {curve.map((p) => (
              <tr key={p.step}>
                <Table.Item className="tabular-nums">{p.step}</Table.Item>
                <Table.Item className="text-right tabular-nums">{num(p.loss)}</Table.Item>
              </tr>
            ))}
          </Table>
        </div>
      )}
    </Section>
  );
}

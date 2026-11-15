// Axis arithmetic for the two charts: tick values, the loss axis and the log axis.

/** Tick values from lo to hi on a 1, 2, 5 step, about n of them. */
export function niceTicks(lo: number, hi: number, n: number): number[] {
  const span = hi - lo || 1;
  const step0 = Math.pow(10, Math.floor(Math.log10(span / n)));
  const step = [1, 2, 5, 10].map((m) => m * step0).find((x) => span / x <= n) ?? step0 * 10;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

export interface LinearAxis {
  lo: number;
  hi: number;
  ticks: number[];
  /** Decimal places that write every tick without rounding. */
  places: number;
}

/** A value axis that starts and ends on a tick and holds the range in six intervals at most. */
export function valueAxis(min: number, max: number): LinearAxis {
  if (!(max > min)) {
    const pad = Math.abs(min) * 0.1 || 0.1;
    min -= pad;
    max += pad;
  }
  const span = max - min;
  const step0 = Math.pow(10, Math.floor(Math.log10(span / 6)));
  let step = step0 * 10;
  for (const m of [1, 2, 5, 10]) {
    const candidate = m * step0;
    const lo = Math.floor(min / candidate + 1e-9) * candidate;
    const hi = Math.ceil(max / candidate - 1e-9) * candidate;
    if ((hi - lo) / candidate <= 6 + 1e-9) {
      step = candidate;
      break;
    }
  }
  const lo = Math.floor(min / step + 1e-9) * step;
  const hi = Math.ceil(max / step - 1e-9) * step;
  const ticks: number[] = [];
  for (let v = lo; v <= hi + step * 1e-6; v += step) ticks.push(+v.toFixed(10));
  return { lo, hi, ticks, places: Math.max(0, -Math.floor(Math.log10(step) + 1e-9)) };
}

export interface LogAxis {
  /** The exponents of ten the axis runs between. */
  lo: number;
  hi: number;
  exponents: number[];
}

/** A log axis in whole decades that holds every value, each raised to floor, and reaches 0.01. */
export function logAxis(values: number[], floor = 1e-3): LogAxis {
  const kept = values.map((v) => Math.max(v, floor));
  const lo = Math.floor(Math.log10(kept.length ? Math.min(...kept) : floor) + 1e-9);
  let hi = Math.ceil(Math.log10(Math.max(...kept, 1e-2)) - 1e-9);
  if (hi <= lo) hi = lo + 1;
  const exponents: number[] = [];
  for (let e = lo; e <= hi; e++) exponents.push(e);
  return { lo, hi, exponents };
}

/** A power of ten written out, such as 0.01 or 100. */
export function decade(e: number): string {
  return e < 0 ? (10 ** e).toFixed(-e) : String(10 ** e);
}

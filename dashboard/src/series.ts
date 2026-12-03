import { OTHER_SERIES_COLOR, seriesSlotColor } from "@parallelworks/ui";

// The three sets of weights are the page's only series, always in this order and each always in
// the same color. A chart about the making of one set of weights draws in that set's color.
//
// The colors are the package's series colors 5, 2 and 3 (blue, orange, pink). Its first three
// (teal, orange, pink) keep neighbors apart, but teal and pink are close to the same color with
// deuteranopia, and stock against fine-tuned is the comparison this page is read for. This set
// keeps every pair apart in light and in dark; docs/dashboard.md records the check.
export const WEIGHTS = ["stock", "abliterated", "finetuned"] as const;

const COLORS: Record<string, string> = {
  stock: seriesSlotColor(5),
  abliterated: seriesSlotColor(2),
  finetuned: seriesSlotColor(3),
};

/** The color of a set of weights; neutral for a label this page does not know. A loop names more
 *  weights than three, and each takes the color of its family: stock, abliterated or fine-tuned. */
export function weightsColor(label: string, family?: string | null): string {
  return COLORS[label] ?? (family ? COLORS[family] : undefined) ?? OTHER_SERIES_COLOR;
}

/** The color of marks that belong to no series, such as a trial off the Pareto front. */
export const NEUTRAL = OTHER_SERIES_COLOR;

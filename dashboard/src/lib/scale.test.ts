import assert from "node:assert/strict";
import { test } from "node:test";
import { decade, logAxis, niceTicks, valueAxis } from "./scale.ts";

test("ticks fall on a 1, 2, 5 step", () => {
  assert.deepEqual(niceTicks(0, 300, 6), [0, 50, 100, 150, 200, 250, 300]);
  assert.deepEqual(niceTicks(0, 60, 6), [0, 10, 20, 30, 40, 50, 60]);
  assert.deepEqual(niceTicks(0, 0, 6).length > 0, true);
});

test("the value axis starts and ends on a tick", () => {
  const axis = valueAxis(0.42, 2.31);
  assert.equal(axis.lo <= 0.42 && axis.hi >= 2.31, true);
  assert.equal(axis.ticks[0], axis.lo);
  assert.equal(axis.ticks.at(-1), axis.hi);
  assert.equal(axis.ticks.length <= 7, true);
  assert.equal(axis.places, 1);
});

test("the value axis holds a single value", () => {
  const axis = valueAxis(1.2, 1.2);
  assert.equal(axis.lo < 1.2 && axis.hi > 1.2, true);
});

test("the log axis runs in whole decades and reaches 0.01", () => {
  assert.deepEqual(logAxis([0.004, 0.3, 2.5]), { lo: -3, hi: 1, exponents: [-3, -2, -1, 0, 1] });
  assert.deepEqual(logAxis([0]), { lo: -3, hi: -2, exponents: [-3, -2] });
  assert.deepEqual(logAxis([]), { lo: -3, hi: -2, exponents: [-3, -2] });
  assert.equal(decade(-2), "0.01");
  assert.equal(decade(2), "100");
});

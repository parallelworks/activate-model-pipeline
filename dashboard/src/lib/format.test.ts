import assert from "node:assert/strict";
import { test } from "node:test";
import { dur, liveNote, num, pct, runLabel, runLine, short, shownRun, weightsName } from "./format.ts";

test("durations read in their two largest units", () => {
  assert.equal(dur(null), "");
  assert.equal(dur(7), "7 s");
  assert.equal(dur(65), "1 min 05 s");
  assert.equal(dur(3900), "1 h 05 min");
  assert.equal(dur(-4), "0 s");
});

test("numbers keep three significant figures at most", () => {
  assert.equal(num(12), "12");
  assert.equal(num(0.012345), "0.0123");
  assert.equal(num(1.5), "1.5");
  assert.equal(num(123.456), "123.5");
  assert.equal(num("n/a"), "n/a");
});

test("shares and check values", () => {
  assert.equal(pct(1, 3), "33%");
  assert.equal(pct(1, 0), "");
  assert.equal(short(true), "yes");
  assert.equal(short("abcdefghijklmnop"), "abcdefghijkl");
  assert.equal(short(0.25), "0.25");
  assert.equal(short(null), "");
});

test("the run state maps to a status and a word", () => {
  assert.deepEqual(runLabel({ state: "failed" }), ["failed", "Stopped"]);
  assert.deepEqual(runLabel({ state: "paused" }), ["pending", "paused"]);
  assert.deepEqual(runLabel(undefined), ["pending", "Not started"]);
});

test("a finished stage shows its recorded note", () => {
  assert.equal(liveNote({}, { stage: "gate", status: "done", note: "GO" }), "GO");
  assert.equal(liveNote({}, { stage: "gate", status: "done" }), "");
});

test("a running stage says what it is doing", () => {
  const search = { stage: "abliterate", status: "running" };
  assert.equal(liveNote({ heretic: { completed: 12, n_trials: 60 } }, search), "trial 12 of 60 complete");
  assert.equal(liveNote({ heretic: { completed: 60, n_trials: 60, finished: true } }, search), "exporting the chosen trial");
  const tune = { stage: "finetune", status: "running" };
  assert.equal(liveNote({ finetune: { phase: "training", step: 40, max_steps: 300 } }, tune), "step 40 of 300");
  assert.equal(liveNote({ finetune: { phase: "merging" } }, tune), "saving the adapter and merging");
  assert.equal(liveNote({ finetune: { phase: "" } }, tune), "loading the model");
});

test("a running evaluation counts generated responses", () => {
  const stage = { stage: "baseline", status: "running" };
  const evaluation = { label: "stock", section: "refusal", pass: 1, done: 30, total: 120 };
  assert.equal(liveNote({ evaluation }, stage), "stock weights, domain prompts: 30 of 120 generated");
  assert.equal(
    liveNote({ evaluation: { ...evaluation, pass: 2 } }, stage),
    "stock weights, domain prompts: 30 of 120 generated, pass 2",
  );
  assert.equal(
    liveNote({ evaluation: { label: "stock", section: "knowledge", total: 0 } }, stage),
    "stock weights, knowledge",
  );
  assert.equal(liveNote({}, stage), "");
});

test("weights are named, and an unknown label shows as sent", () => {
  assert.equal(weightsName("finetuned"), "Fine-tuned");
  assert.equal(weightsName("distilled"), "distilled");
});

test("a run in the picker reads as its directory and where it stands", () => {
  assert.equal(runLine({ id: "a/m", directory: "a", state: "running", stage: "finetune" }), "a: running, stage finetune");
  assert.equal(runLine({ id: "a/m", directory: "a", state: "stalled" }), "a: marked running, no activity for over an hour");
  assert.match(runLine({ id: "a/m", directory: "a", state: "finished", ended: "2026-11-14T02:10:00Z" }), /^a: finished \S.*\d/);
  assert.equal(runLine({ id: "a/m", state: "failed" }), "stopped");
  assert.equal(runLine({ id: "a/m", directory: "a" }), "a: not started");
});

test("the page shows the run its address names only while the server lists it", () => {
  const list = { runs: [{ id: "a/m" }, { id: "b/m" }], default: "a/m" };
  assert.equal(shownRun("b/m", list), "b/m");
  assert.equal(shownRun("gone/m", list), null);
  assert.equal(shownRun(null, list), null);
  assert.equal(shownRun("b/m", null), "b/m");
});

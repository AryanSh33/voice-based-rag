// Run: node --test tests/flowbar.test.mjs
import assert from "node:assert/strict";
import { test } from "node:test";
import { INITIAL, levelsFrom, reduce, splitAnswer } from "../flowbar/flowbar.mjs";

const run = (...events) => events.reduce(reduce, INITIAL);
const result = { question: "q", answer: "a" };

test("voice question runs listening -> transcribing -> thinking -> result -> speaking -> result", () => {
  const modes = [];
  [{ type: "listen" }, { type: "stop" }, { type: "stage", label: "Searching" }, { type: "result", result }, { type: "speak" }, { type: "cancel" }]
    .reduce((s, e) => { const n = reduce(s, e); modes.push(n.mode); return n; }, INITIAL);
  assert.deepEqual(modes, ["listening", "transcribing", "thinking", "result", "speaking", "result"]);
});

test("a late result after cancel is ignored and returns the same object", () => {
  const s = run({ type: "ask", question: "q" }, { type: "cancel" });
  assert.equal(s.mode, "idle");
  assert.equal(reduce(s, { type: "result", result }), s);
});

test("Esc while typing over a card returns to the card, and the dot keeps its tone after closing", () => {
  const s = run({ type: "ask", question: "q" }, { type: "result", result }, { type: "type" }, { type: "cancel" });
  assert.equal(s.mode, "result");
  const closed = reduce(s, { type: "cancel" });
  assert.deepEqual([closed.mode, closed.result, closed.tone], ["idle", null, "ok"]);
});

test("a tap that is too short goes back to idle with a hint", () => {
  assert.deepEqual([run({ type: "listen" }, { type: "too_short" })].map((s) => [s.mode, s.hint]), [["idle", "Didn't catch that"]]);
});

test("splitAnswer keeps every word and does not cut before a number", () => {
  assert.deepEqual(splitAnswer("The scheme covers small firms. It pays half."), ["The scheme covers small firms.", "It pays half."]);
  assert.deepEqual(splitAnswer("यह योजना छोटे व्यवसायों के लिए है। यह आधा देती है।"), ["यह योजना छोटे व्यवसायों के लिए है।", "यह आधा देती है।"]);
  assert.equal(splitAnswer("The total amount paid is Rs. 500 a year.")[0], "");
  assert.deepEqual(splitAnswer("Yes."), ["", "Yes."]);
});

test("levels are 21, symmetric and clamped", () => {
  const l = levelsFrom(new Uint8Array(512).fill(255), 48000, 1024);
  assert.equal(l.length, 21);
  assert.ok(l.every((v, i) => v === 1 && v === l[20 - i]));
  assert.ok(levelsFrom(new Uint8Array(512), 48000, 1024).every((v) => v === 0));
});

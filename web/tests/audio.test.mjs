// Run with:  node --test web/tests
// The parts of playback that need no audio device: note timing, gain staging and the output clipper.
import assert from "node:assert/strict";
import { test } from "node:test";

import { meanPolyphony, planPlayback, softClipCurve, velocityGain } from "../audio.js";

const track = (id, notes, extra = {}) => ({ track_id: id, program: 0, is_drum: false, notes, ...extra });

test("every note starts at beat * 60 / bpm: one constant tempo for the whole piece", () => {
  const melody = Array.from({ length: 64 }, (_, i) => [i * 0.5, 0.5, 60 + (i % 12), 90]);
  const drums = Array.from({ length: 128 }, (_, i) => [i * 0.25, 0.1, 36, 100]);
  const plan = planPlayback({ tracks: [track(0, melody), track(9, drums, { is_drum: true })] }, 96);
  assert.equal(plan.events.length, 192);
  for (let i = 1; i < plan.events.length; i++) assert.ok(plan.events[i - 1].time <= plan.events[i].time, "sorted by time");
  const spb = 60 / 96;
  for (const e of plan.events.filter((x) => !x.drum)) {
    const beat = e.time / spb;
    assert.ok(Math.abs(beat * 2 - Math.round(beat * 2)) < 1e-9, `melody note on the 8th-note grid (${beat})`);
  }
  assert.ok(Math.abs(plan.events.at(-1).time - 127 * 0.25 * spb) < 1e-12);
});

test("a missing or invalid tempo plays at 120 BPM", () => {
  for (const bpm of [undefined, null, 0, -5, NaN, "abc"]) {
    assert.equal(planPlayback({ tracks: [track(0, [[2, 1, 60, 80]])] }, bpm).events[0].time, 1);
  }
});

test("muted and empty tracks are left out, and more tracks share the mix level", () => {
  const notes = [[0, 1, 60, 80]];
  const one = planPlayback({ tracks: [track(0, notes)] }, 120);
  const four = planPlayback({ tracks: [0, 1, 2, 3].map((i) => track(i, notes)).concat([track(5, [])]) }, 120);
  assert.equal(four.events.length, 4);
  assert.ok(Math.abs(four.mix - one.mix / 2) < 1e-12);
  const muted = planPlayback({ tracks: [0, 1, 2, 3].map((i) => track(i, notes)) }, 120, new Set([1, 2]));
  assert.equal(muted.events.length, 2);
});

test("polyphony: a melody is 1, legato does not count as overlap, block chords are scaled down", () => {
  assert.equal(meanPolyphony([[0, 1, 60, 80], [1, 1, 62, 80], [2, 1, 64, 80]]), 1);
  const chords = [0, 4, 8].flatMap((t) => [60, 64, 67, 71].map((p) => [t, 4, p, 80]));
  assert.equal(meanPolyphony(chords), 4);
  const plan = planPlayback({ tracks: [track(0, [[0, 4, 72, 80]]), track(1, chords)] }, 120);
  const lead = plan.events.find((e) => e.pitch === 72).gain;
  const chordNote = plan.events.find((e) => e.pitch === 60).gain;
  assert.ok(Math.abs(chordNote - lead / 2) < 1e-12);
});

test("velocity maps to a gain in (0, 1] that rises with velocity", () => {
  let prev = 0;
  for (let v = 0; v <= 127; v++) {
    const g = velocityGain(v);
    assert.ok(g > prev && g <= 1);
    prev = g;
  }
  assert.equal(velocityGain(127), 1);
  assert.equal(velocityGain(200), 1);
});

test("the output clipper is transparent below 0.8 and never reaches full scale", () => {
  const curve = softClipCurve();
  const n = curve.length;
  for (let i = 0; i < n; i++) {
    const x = (i / (n - 1)) * 2 - 1;
    if (Math.abs(x) <= 0.8) assert.ok(Math.abs(curve[i] - x) < 1e-6);
    assert.ok(Math.abs(curve[i]) < 0.98);
    if (i) assert.ok(curve[i] >= curve[i - 1], "monotonic");
  }
});

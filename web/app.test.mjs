import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import test from "node:test";
import { CAP, earn, play } from "./game.js";

const plan = (f) => Array.from({ length: 24 }, (_, i) => f(i));
const near = (a, b, tol = 1e-9) => assert.ok(Math.abs(a - b) < tol, `${a} is not ${b}`);

test("four hours in and four hours out loses 10% of the energy", () => {
  const { trades, levels } = play(plan((h) => (h < 4 ? -1 : h >= 20 ? 1 : 0)));
  near(-trades.slice(0, 16).reduce((a, b) => a + b), 4);
  near(trades.slice(80).reduce((a, b) => a + b), 3.6);
  near(levels.at(-1), 0);
});

test("an empty battery sells nothing and a full one stops buying", () => {
  assert.equal(earn(play(plan(() => 1)).trades, Array(96).fill(100)), 0);
  near(play(plan(() => -1)).levels.at(-1), CAP);
});

test("no plan in the game earns more than the perfect plan from Python", () => {
  const dir = new URL("./data/days/", import.meta.url);
  let seed = 7;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  for (const f of readdirSync(dir).slice(-30)) {
    const d = JSON.parse(readFileSync(new URL(f, dir)));
    if (d.actual.length !== 96) continue;
    const hour = plan((h) => d.actual.slice(h * 4, h * 4 + 4).reduce((a, b) => a + b));
    const sorted = [...hour].sort((a, b) => a - b);
    const plans = [plan((h) => (hour[h] <= sorted[4] ? -1 : hour[h] >= sorted[19] ? 1 : 0)), ...Array.from({ length: 50 }, () => plan(() => Math.floor(rnd() * 3) - 1))];
    for (const p of plans) assert.ok(earn(play(p).trades, d.actual) <= d.perfect.profit + 0.02, f);
  }
});

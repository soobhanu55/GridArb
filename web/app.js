// GridArb Arena front end. No build step and no dependencies: serve this folder with any static server.
import { CAP, SLOT, earn, play } from "./game.js";

const $ = (id) => document.getElementById(id);
const euro = (v, sign) => `${v < 0 ? "−" : sign ? "+" : ""}€${Math.abs(v).toLocaleString("en-GB", { maximumFractionDigits: 0 })}`;
const price = (v) => `${v < 0 ? "−" : ""}${Math.abs(v).toFixed(0)}`;
const BASE = "last_week";
const PALETTE = ["chronos2", "timesfm", "random_forest", "xgb", "linear", "yesterday"];
const cache = new Map();

function h(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k.startsWith("on") ? e.addEventListener(k.slice(2), v) : k === "style" ? e.setAttribute("style", v) : k in e ? (e[k] = v) : e.setAttribute(k, v);
  e.append(...kids.filter((k) => k != null));
  return e;
}
function s(tag, props = {}, ...kids) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(props)) e.setAttribute(k, v);
  e.append(...kids);
  return e;
}
const get = (path) => {
  if (!cache.has(path)) cache.set(path, fetch(path).then((r) => { if (!r.ok) throw new Error(`${path}: ${r.status}`); return r.json(); }).catch((e) => { cache.delete(path); throw e; }));
  return cache.get(path);
};
const longDay = (d) => new Date(`${d}T12:00Z`).toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
const shortDay = (d) => new Date(`${d}T12:00Z`).toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });
const addDays = (d, n) => new Date(Date.parse(`${d}T12:00Z`) + n * 864e5).toISOString().slice(0, 10);
const berlin = new Intl.DateTimeFormat("en-GB", { timeZone: "Europe/Berlin", hour: "2-digit", minute: "2-digit" });
const clock = (iso) => berlin.format(new Date(iso));
const times = (day) => { const n = (day.actual ?? Object.values(day.entries)[0].forecast).length, t0 = Date.parse(day.start); return Array.from({ length: n }, (_, i) => berlin.format(t0 + i * 9e5)); };

let S; // data/summary.json
const color = (k) => { const i = PALETTE.indexOf(k); return k === BASE ? "var(--base)" : `var(--s${i < 0 ? 7 : i + 1})`; };
const nameOf = (k) => S.models[k]?.name ?? k;
const legendKey = (c, kind = "") => h("i", { className: `key ${kind}`, style: `--c:${c}` });

/* ---------- one line chart for the whole page ---------- */
const tip = $("tip");
function showTip(ev, title, rows) {
  tip.replaceChildren(h("p", {}, title), ...rows.map(([c, val, label]) => h("div", {}, legendKey(c), h("b", {}, val), label)));
  tip.hidden = false;
  const w = tip.offsetWidth, x = ev.clientX + 16 + w > innerWidth ? ev.clientX - w - 16 : ev.clientX + 16;
  tip.style.left = `${Math.max(8, x)}px`;
  tip.style.top = `${Math.min(ev.clientY + 12, innerHeight - tip.offsetHeight - 8)}px`;
}
const hideTip = () => (tip.hidden = true);
function ticks(lo, hi, n = 5) {
  const raw = (hi - lo || 1) / n, mag = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((m) => m >= raw);
  const out = [];
  for (let v = Math.floor(lo / step) * step; v < hi + step; v += step) out.push(+v.toFixed(6));
  return out;
}
// Daylight in Berlin, so a price curve can be read against the sun that shapes it.
function sun(d) {
  const n = (Date.parse(`${d}T12:00Z`) - Date.parse(`${d.slice(0, 4)}-01-01T12:00Z`)) / 864e5, dec = -0.4093 * Math.cos((2 * Math.PI * (n + 10)) / 365);
  const half = (Math.acos(-Math.tan(0.9163) * Math.tan(dec)) * 12) / Math.PI, noon = new Date(`${d}T12:00Z`).toLocaleString("en-GB", { timeZone: "Europe/Berlin", hour: "2-digit" }) === "14" ? 13.1 : 12.1;
  return [(noon - half) / 24, (noon + half) / 24];
}
function chart(el, spec) {
  el._spec = spec;
  if (!el._ro) { el._ro = new ResizeObserver(() => { if (el._w !== el.clientWidth) draw(el); }); el._ro.observe(el); }
  draw(el);
}
function draw(el) {
  const { labels, series, fmt, day, bars, title, xTicks, height = 320, zero } = el._spec;
  const W = (el._w = el.clientWidth), H = height, L = 48, R = 12, T = 14, barH = bars ? 54 : 0, B = 26 + barH, n = labels.length;
  if (!W) return;
  const vals = series.flatMap((x) => x.values).filter(Number.isFinite), yt = ticks(Math.min(0, ...vals), Math.max(0, ...vals));
  const lo = yt[0], hi = yt.at(-1), X = (i) => L + ((W - L - R) * (i + 0.5)) / n, Y = (v) => T + (H - T - B) * (1 - (v - lo) / (hi - lo));
  const svg = s("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": title });
  if (day) {
    const [a, b] = sun(day), id = `sky-${el.id}`, stop = (o, c) => s("stop", { offset: o, "stop-color": c });
    svg.append(s("defs", {}, s("linearGradient", { id }, stop(a - 0.04, "var(--night)"), stop(a + 0.08, "var(--noon)"), stop(b - 0.08, "var(--noon)"), stop(b + 0.04, "var(--night)"))),
      s("rect", { x: L, y: T, width: W - L - R, height: H - T - B, rx: 6, fill: `url(#${id})` }));
  }
  for (const v of yt) {
    svg.append(s("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: v === 0 ? "var(--soft)" : "var(--line)", "stroke-width": 1 }));
    const t = s("text", { x: L - 8, y: Y(v) + 4, "text-anchor": "end" }); t.textContent = fmt(v); svg.append(t);
  }
  const every = Math.max(1, Math.ceil(xTicks.length / Math.max(2, Math.floor((W - L) / 62))));
  xTicks.forEach(([i, text], k) => { if (k % every) return; const t = s("text", { x: X(i), y: H - B + 18, "text-anchor": "middle" }); t.textContent = text; svg.append(t); });
  if (bars) {
    const mid = H - barH / 2 + 4, bw = Math.max(1.5, (W - L - R) / n - 1);
    svg.append(s("line", { x1: L, x2: W - R, y1: mid, y2: mid, stroke: "var(--line)" }));
    bars.forEach((v, i) => { if (Math.abs(v) > 1e-3) { const bh = Math.max(2, (Math.abs(v) / SLOT) * 20); svg.append(s("rect", { x: X(i) - bw / 2, y: v > 0 ? mid - bh : mid, width: bw, height: bh, fill: v > 0 ? "var(--sell)" : "var(--buy)" })); } });
  }
  if (zero) svg.append(s("line", { x1: L, x2: W - R, y1: Y(0), y2: Y(0), stroke: "var(--soft)", "stroke-width": 1.5, "stroke-dasharray": "6 4" }));
  for (const x of series) {
    let d = "", pen = "M";
    x.values.forEach((v, i) => { if (Number.isFinite(v)) { d += `${pen}${X(i).toFixed(1)} ${Y(v).toFixed(1)}`; pen = "L"; } else pen = "M"; });
    const p = s("path", { d, fill: "none", stroke: x.color, "stroke-width": x.width ?? 2, "stroke-linejoin": "round", "stroke-linecap": "round" });
    if (x.dash) p.setAttribute("stroke-dasharray", "5 5");
    svg.append(p);
    if (x.reveal && !matchMedia("(prefers-reduced-motion: reduce)").matches) requestAnimationFrame(() => { const len = p.getTotalLength(); p.animate([{ strokeDasharray: `${len}`, strokeDashoffset: len }, { strokeDasharray: `${len}`, strokeDashoffset: 0 }], { duration: 1100, easing: "ease-out" }); x.reveal = false; });
  }
  const cross = s("line", { y1: T, y2: H - B, stroke: "var(--soft)", visibility: "hidden" }), hit = s("rect", { x: L, y: 0, width: W - L - R, height: H, fill: "transparent", style: "touch-action:pan-y" });
  svg.append(cross, hit);
  hit.addEventListener("pointermove", (ev) => {
    const box = svg.getBoundingClientRect(), i = Math.max(0, Math.min(n - 1, Math.floor(((ev.clientX - box.left - L) / (W - L - R)) * n)));
    cross.setAttribute("x1", X(i)); cross.setAttribute("x2", X(i)); cross.setAttribute("visibility", "visible");
    const rows = series.filter((x) => Number.isFinite(x.values[i])).map((x) => [x.color, fmt(x.values[i]), x.name]);
    if (series.length > 3) rows.sort((a, b) => series.find((x) => x.name === b[2]).values[i] - series.find((x) => x.name === a[2]).values[i]);
    if (bars && Math.abs(bars[i]) > 1e-3) rows.push([bars[i] > 0 ? "var(--sell)" : "var(--buy)", `${(Math.abs(bars[i]) / SLOT).toFixed(1)} MW`, bars[i] > 0 ? "selling" : "buying"]);
    showTip(ev, labels[i], rows);
  });
  hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
  el.replaceChildren(svg);
}
const hourTicks = (labels) => labels.map((t, i) => [i, t]).filter(([, t]) => t.endsWith(":00") && +t.slice(0, 2) % 3 === 0);

/* ---------- the game ---------- */
let lastGame;
async function newGame() {
  const box = $("game"), byDay = new Set(S.days.map((d) => d.day));
  const options = S.days.filter((d) => byDay.has(addDays(d.day, -1)) && byDay.has(addDays(d.day, -7)) && d.day !== lastGame);
  const pick = options[Math.floor(Math.random() * options.length)].day;
  box.classList.add("loading");
  const [today, before, week] = await Promise.all([pick, addDays(pick, -1), addDays(pick, -7)].map((d) => get(`data/days/${d}.json`)));
  box.classList.remove("loading");
  lastGame = pick;
  if ([today, before, week].some((d) => d.actual.length !== 96)) return newGame(); // clock-change day
  const plan = Array(24).fill(0), labels = times(today);
  const plot = h("div", { className: "chart", id: "game-chart" }), level = h("i"), levelText = h("span"), result = h("div");
  const hours = plan.map((_, i) => h("button", { className: "hour", type: "button" }, `${i}`, h("b")));
  const go = h("button", { className: "btn", type: "button", onclick: lock }, "Lock in my plan"), clear = h("button", { className: "btn quiet", type: "button", onclick: () => { plan.fill(0); paint(); } }, "Clear");
  const hints = [{ name: "The day before", values: before.actual, color: "var(--base)" }, { name: "Same day last week", values: week.actual, color: "var(--base)", dash: true }];
  let done = false, brush = null;

  function paint() {
    const { trades, levels } = play(plan);
    hours.forEach((b, i) => {
      const moved = trades.slice(i * 4, i * 4 + 4).reduce((a, t) => a + Math.abs(t), 0), word = plan[i] < 0 ? "buy" : plan[i] > 0 ? "sell" : "";
      b.className = `hour ${moved > 1e-6 ? word : ""}`;
      b.lastChild.textContent = moved > 1e-6 ? word : word ? (plan[i] < 0 ? "full" : "empty") : "";
      b.setAttribute("aria-label", `${i}:00 to ${i + 1}:00, ${word || "wait"}`);
    });
    const peak = Math.max(...levels), left = levels.at(-1);
    level.style.setProperty("--w", `${(peak / CAP) * 100}%`);
    const bought = -trades.reduce((a, t) => a + Math.min(0, t), 0), sold = trades.reduce((a, t) => a + Math.max(0, t), 0);
    levelText.textContent = bought ? `Fills to ${peak.toFixed(1)} of ${CAP} MWh. Bought ${bought.toFixed(1)}, sold ${sold.toFixed(1)}.${left > 0.05 ? ` ${left.toFixed(1)} MWh left at midnight earns nothing.` : ""}` : "The battery starts empty, so buy first.";
    go.disabled = done || !(sold > 0 || bought > 0);
    return trades;
  }
  const next = (v) => (v === 0 ? -1 : v < 0 ? 1 : 0);
  hours.forEach((b, i) => {
    b.addEventListener("pointerdown", (e) => { if (done) return; e.preventDefault(); b.focus(); brush = plan[i] = next(plan[i]); paint(); });
    b.addEventListener("click", (e) => { if (!done && e.detail === 0) { plan[i] = next(plan[i]); paint(); } }); // keyboard
  });
  const strip = h("div", { className: "hours align", role: "group", "aria-label": "Your plan, hour by hour" }, ...hours);
  strip.addEventListener("pointermove", (e) => { const i = hours.indexOf(document.elementFromPoint(e.clientX, e.clientY)?.closest(".hour")); if (brush !== null && i >= 0 && plan[i] !== brush) { plan[i] = brush; paint(); } });
  addEventListener("pointerup", () => (brush = null));

  function lock() {
    done = true;
    hours.forEach((b) => (b.disabled = true)); clear.remove(); go.remove();
    const trades = paint(), mine = earn(trades, today.actual), best = today.perfect.profit;
    const rows = [["You", mine, "you"], ...Object.entries(today.entries).map(([k, e]) => [nameOf(k), e.profit, ""])].sort((a, b) => b[1] - a[1]);
    const beaten = rows.length - 1 - rows.findIndex((r) => r[2] === "you"), total = rows.length - 1;
    chart(plot, { ...base, series: [...hints, { name: "Real price", values: today.actual, color: "var(--real)", width: 3, reveal: true }] });
    const verdict = beaten === total ? `You beat all ${total} models.` : beaten === 0 ? "Every model beat you today." : `You beat ${beaten} of ${total} models.`;
    const text = `GridArb Arena, ${shortDay(pick)}: ${euro(mine)}, beat ${beaten} of ${total} models\n${plan.map((v) => (v < 0 ? "🟦" : v > 0 ? "🟧" : "⬜")).join("")}\n${location.origin}${location.pathname}`;
    const share = h("button", { className: "btn quiet", type: "button", onclick: async () => { try { await navigator.clipboard.writeText(text); share.textContent = "Copied"; } catch { share.textContent = "Copying is blocked by your browser"; } } }, "Copy my result");
    const bar = ([label, v, cls]) => h("li", { className: cls }, h("span", {}, label), h("span", { className: "track" }, h("span", { className: "fill", style: `width:${Math.max(0, (v / best) * 100)}%` })), h("span", { className: "num" }, euro(v)));
    result.className = "result";
    result.append(h("h3", {}, `${euro(mine)}. ${verdict}`), h("ol", { className: "finish" }, bar(["Perfect plan", best, "perfect"]), ...rows.map(bar)),
      h("div", { className: "game-foot" }, h("button", { className: "btn", type: "button", onclick: newGame }, "Play another day"), share, h("a", { href: "#day", onclick: () => openDay(pick) }, "See what the models did")));
  }
  const base = { labels, fmt: price, day: pick, xTicks: hourTicks(labels), title: `Power prices around ${longDay(pick)}`, height: 300 };
  box.replaceChildren(
    h("div", { className: "game-head" }, h("div", {}, h("strong", {}, longDay(pick)), h("span", { className: "note" }, "Click or drag across the hours: once to buy, again to sell, again to wait.")),
      h("div", { className: "legend" }, h("span", {}, legendKey("var(--base)"), "The day before"), h("span", {}, legendKey("var(--base)", "dash"), "Same day last week"), h("span", {}, legendKey("var(--real)"), "Real price, hidden until you lock in"))),
    plot, strip, h("div", { className: "game-foot" }, h("div", { className: "level" }, levelText, level), clear, go), result);
  chart(plot, { ...base, series: hints });
  paint();
}

/* ---------- standings ---------- */
const view = { mode: "all", span: 0, sort: "profit", hidden: new Set() };
function standings() {
  const live = S.days.filter((d) => d.mode === "live").length;
  let days = view.mode === "live" ? S.days.filter((d) => d.mode === "live") : S.days;
  if (view.span) days = days.slice(-view.span);
  const perfect = days.reduce((a, d) => a + d.perfect, 0);
  const rows = Object.keys(S.models).map((k) => {
    const got = days.map((d) => d.scores[k]);
    const known = got.filter(Boolean);
    const profit = known.reduce((a, x) => a + x[0], 0);
    return { k, profit, share: profit / perfect, wins: days.filter((d) => d.scores[k] && d.scores[BASE] && d.scores[k][0] > d.scores[BASE][0]).length, mae: known.reduce((a, x) => a + x[1], 0) / known.length, missed: got.length - known.length, played: known.length };
  }).filter((r) => r.played);
  [...rows].sort((a, b) => a.mae - b.mae).forEach((r, i) => (r.maeRank = i + 1));
  const byProfit = [...rows].sort((a, b) => b.profit - a.profit), top = byProfit[0], low = rows.find((r) => r.k === BASE);
  byProfit.forEach((r, i) => (r.rank = i + 1));

  const seg = (items, now, set) => h("div", { className: "seg", role: "group" }, ...items.map(([v, text, off]) => h("button", { type: "button", ariaPressed: String(v === now), disabled: !!off, onclick: () => { set(v); standings(); } }, text)));
  $("range").replaceChildren(
    seg([[30, "30 days"], [90, "90 days"], [0, "All"]], view.span, (v) => (view.span = v)),
    seg([["all", "Replayed and live"], ["live", `Live only (${live})`, !live]], view.mode, (v) => (view.mode = v)));

  $("verdict").textContent = top.k === BASE ? "Nobody beats last week’s prices" : `${nameOf(top.k)} is ahead`;
  const first = byProfit.reduce((a, r) => (r.mae < a.mae ? r : a));
  $("verdict-text").textContent = `Over ${days.length} days it earned ${euro(top.profit)}, ${(top.share * 100).toFixed(1)}% of what a perfect plan would have made.`
    + (top.k === BASE ? "" : ` Simply copying last week’s prices earned ${euro(low.profit)}, so the model was worth ${euro(top.profit - low.profit)} more.`)
    + (first.k === top.k ? "" : ` The most accurate forecast came from ${nameOf(first.k)}, which finished ${["first", "second", "third", "fourth", "fifth", "sixth", "seventh"][first.rank - 1] ?? `number ${first.rank}`} on profit.`);

  const cols = [["rank", "Rank"], ["k", "Model"], ["profit", "Profit", 1], ["share", "Share of perfect", 1], ["wins", "Days ahead of last week", 1], ["mae", "Average error, €/MWh", 1]];
  const order = [...rows].sort((a, b) => (view.sort === "mae" || view.sort === "rank" ? a[view.sort] - b[view.sort] : view.sort === "k" ? nameOf(a.k).localeCompare(nameOf(b.k)) : b[view.sort] - a[view.sort]));
  $("board").replaceChildren(
    h("thead", {}, h("tr", {}, ...cols.map(([key, text, num]) => { const th = h("th", { className: num ? "num" : "", scope: "col" }, h("button", { type: "button", onclick: () => { view.sort = key; standings(); } }, text)); if (view.sort === key) th.setAttribute("aria-sort", ["mae", "rank", "k"].includes(key) ? "ascending" : "descending"); return th; }))),
    h("tbody", {}, ...order.map((r) => h("tr", {}, h("td", { className: "big" }, `${r.rank}`), h("td", {}, h("span", { className: "who" }, legendKey(color(r.k), r.k === BASE ? "dash" : ""), nameOf(r.k)), h("small", {}, `${S.models[r.k].about}${r.missed ? ` Missed ${r.missed} days.` : ""}`)),
      h("td", { className: "num big" }, euro(r.profit)), h("td", { className: "num" }, `${(r.share * 100).toFixed(1)}%`), h("td", { className: "num" }, r.k === BASE ? "" : `${r.wins} of ${days.length}`), h("td", { className: "num" }, r.mae.toFixed(1))))));
  $("board-note").textContent = `${live ? `${live} live ${live === 1 ? "day" : "days"} so far. ` : "No live day has been settled yet. "}Replayed days run the same code with only the prices known at the time. Live days are the real proof, because the forecast is saved before the prices exist.`;

  const series = byProfit.filter((r) => r.k !== BASE).map((r) => { let sum = 0; return { k: r.k, name: nameOf(r.k), color: color(r.k), values: days.map((d) => (sum += (d.scores[r.k]?.[0] ?? 0) - (d.scores[BASE]?.[0] ?? 0))) }; });
  $("race-legend").replaceChildren(...series.map((x) => h("button", { type: "button", ariaPressed: String(!view.hidden.has(x.k)), onclick: () => { view.hidden.has(x.k) ? view.hidden.delete(x.k) : view.hidden.add(x.k); standings(); } }, legendKey(x.color), x.name)), h("span", {}, legendKey("var(--soft)", "dash"), `${nameOf(BASE)}, €0`));
  const step = Math.max(1, Math.round(days.length / 7));
  chart($("race"), { labels: days.map((d) => longDay(d.day)), series: series.filter((x) => !view.hidden.has(x.k)), fmt: (v) => euro(v), zero: true, xTicks: days.map((d, i) => [i, shortDay(d.day)]).filter(([i]) => i % step === Math.floor(step / 2)), title: "Running profit compared with copying last week’s prices", height: 340 });
}

/* ---------- inside a day ---------- */
const inside = { day: null, model: null };
const pendingDays = () => S.pending.map((p) => p.day);
const openDay = (d) => { inside.day = d; day(); };
async function day() {
  const waiting = pendingDays().includes(inside.day), all = [...S.days.map((d) => d.day), ...pendingDays()].sort(), at = all.indexOf(inside.day);
  const want = inside.day, d = await get(`data/${waiting ? "forecasts" : "days"}/${want}.json`);
  if (want !== inside.day) return; // the visitor has moved on
  const keys = Object.keys(d.entries);
  if (![...keys, "perfect"].includes(inside.model) || (waiting && inside.model === "perfect")) inside.model = keys.includes("chronos2") ? "chronos2" : keys[0];
  const move = (n) => h("button", { className: "btn quiet", type: "button", disabled: !all[at + n], ariaLabel: n < 0 ? "Previous day" : "Next day", onclick: () => openDay(all[at + n]) }, n < 0 ? "←" : "→");
  const date = h("input", { type: "date", value: want, min: all[0], max: all.at(-1), ariaLabel: "Day", onchange: (e) => { if (all.includes(e.target.value)) openDay(e.target.value); } });
  const select = h("select", { ariaLabel: "Model", onchange: (e) => { inside.model = e.target.value; day(); } }, ...keys.map((k) => h("option", { value: k, selected: k === inside.model }, nameOf(k))), ...(waiting ? [] : [h("option", { value: "perfect", selected: inside.model === "perfect" }, "Perfect plan")]));
  $("day-controls").replaceChildren(move(-1), date, move(1), select);
  const perfect = inside.model === "perfect", e = perfect ? d.perfect : d.entries[inside.model], labels = times(d), name = perfect ? "Perfect plan" : nameOf(inside.model);
  const info = waiting ? `Saved at ${clock(d.created_at)}, before the auction closed at ${clock(d.gate_closure)}. The real prices are not out yet.` : d.mode === "live" ? `Live day. The forecast was saved at ${clock(d.created_at)} the day before.` : "Replayed day.";
  $("day-head").replaceChildren(h("div", {}, h("strong", {}, longDay(want)), h("span", { className: "note" }, info)),
    ...(waiting ? [] : [h("div", {}, h("strong", {}, `${name}: ${euro(e.profit)}`), h("span", { className: "note" }, `Perfect: ${euro(d.perfect.profit)}${perfect ? "" : `, average error ${e.mae.toFixed(1)} €/MWh`}`))]));
  const c = perfect ? "var(--real)" : color(inside.model), series = [];
  if (d.actual) series.push({ name: "Real price", values: d.actual, color: "var(--real)", width: 2.5 });
  if (!perfect) series.push({ name: `${name} forecast`, values: e.forecast, color: c });
  $("day-legend").replaceChildren(...series.map((x) => h("span", {}, legendKey(x.color), x.name)), h("span", {}, legendKey("var(--buy)", "block"), "Buying"), h("span", {}, legendKey("var(--sell)", "block"), "Selling"), h("span", { className: "note", style: "margin:0" }, "Prices in €/MWh"));
  chart($("day-chart"), { labels, series, bars: e.trades, fmt: price, day: want, xTicks: hourTicks(labels), title: `Prices and battery plan, ${longDay(want)}, ${name}`, height: 400 });
}

async function start() {
  S = await fetch("data/summary.json", { cache: "no-cache" }).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); });
  inside.day = S.pending.at(-1)?.day ?? S.days.at(-1).day;
  $("updated").textContent = `Last updated ${new Date(S.generated_at).toLocaleString("en-GB", { dateStyle: "long", timeStyle: "short", timeZone: "Europe/Berlin" })}, Berlin time.`;
  standings();
  await Promise.all([newGame(), day()]);
}
start().catch((e) => { console.error(e); $("game").replaceChildren(h("p", {}, "The results could not be loaded. Reload the page to try again.")); });

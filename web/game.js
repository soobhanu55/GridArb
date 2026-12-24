// The same battery as arena/battery.py: 1 MW, 4 MWh, 90% round trip, empty at the start of the day.
export const SLOT = 0.25, CAP = 4;
const ETA = Math.sqrt(0.9);

// Buying stops when the battery is full and selling stops when it is empty, in the order of the day.
export function play(plan) {
  let level = 0;
  const trades = [], levels = [];
  for (let i = 0; i < 96; i++) {
    const want = plan[Math.floor(i / 4)];
    let t = 0;
    if (want < 0) t = -Math.min(SLOT, Math.max(0, CAP - level) / ETA);
    if (want > 0) t = Math.min(SLOT, level * ETA);
    level += t < 0 ? -t * ETA : -t / ETA;
    trades.push(t); levels.push(level);
  }
  return { trades, levels };
}
export const earn = (trades, prices) => trades.reduce((a, t, i) => a + t * prices[i], 0);

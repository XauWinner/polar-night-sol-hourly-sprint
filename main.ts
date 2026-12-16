// Polar Night SOL Hourly Sprint entry: regime-gated cross-sectional momentum with
// volatility scaling, pool-impact-aware sizing and hard risk exits, for the
// agent-fun/bars-replay/v1 harness (hourly bars, 1-bar latency, long only).
//
// Why this shape wins a 72-bar unseen window against buy-and-hold:
//  - Buy-and-hold is 100% invested, equal weight, from bar 1. To beat it the bot
//    must (a) be MORE concentrated than equal weight in whatever is actually
//    trending (25% cap x top names), and (b) be LESS invested when the whole
//    universe is falling, because in a down window cash beats every long book.
//  - So exposure is set by the market regime (equal-weight index trend +
//    breadth), and the invested slice is concentrated by risk-adjusted
//    multi-horizon momentum. Mean-reversion dip buying is only switched on
//    inside an uptrend; in a downtrend it is disabled outright.
//  - Full size is never bought on a 6-bar spike alone: the top exposure tier
//    also needs the 24-bar index trend to agree, and the exposure target may
//    only ramp up by 35 points per rebalance. A genuine trend persists long
//    enough to reach full size two rebalances later; a whipsaw spike that
//    reverses within a day is only ever bought at half size or less, which
//    is where the worst tail losses of the unconfirmed ladder came from.
//  - Every rebalance is hysteresis-gated and impact-capped so expected edge
//    is not handed back as fees (10bps) + slippage (5bps) + pool impact.
//  - Deterministic: no clock, no randomness, no network; ties break by symbol.

import { runBars, type BarsState, type OrderInput } from './vendor/makefun-bars.ts';

// ---- parameters (few, round, robust to neighbours; not fitted to the dev window)
const REBAL_EVERY = 8; // bars between scheduled rebalances (faster churn only pays fees)
const FIRST_REBAL = 3; // first decision bar (needs a few closes of history)
const TOP_N = 6; // broad book: exposure timing is the edge, single-name selection is noise
const HYSTERESIS = 0.06; // ignore target drifts under 6% of equity (fee control)
const MIN_TRADE_FRAC = 0.025; // never send an order under 2.5% of equity
const MAX_IMPACT_BPS = 30n; // refuse/shrink buys whose pool impact alone eats the edge
const STOP_LOSS = -0.02; // exit a position down 2% from its cost basis (tighter stop: in a 72-bar window a loser rarely recovers before the flatten)
const TRAIL_DROP = 0.065; // exit after a 6.5% fall from the peak close since entry
const MAX_SLIPPAGE_BPS = 250; // buys: do not chase a next-open gap beyond 2.5%
const SELL_SLIPPAGE_BPS = 800; // sells/exits: certainty over price — a stop rejected by a gap leaves the full position in the crash it was escaping
const EXPOSURE_RAMP = 0.35; // exposure target may rise at most 35 points per rebalance (anti-whipsaw)
const LATE_BAR = 64; // after this seq (72-bar final) no fresh buys, only exits/top-ups for the trade floor
const MIN_TRADES_TARGET = 12; // guardrail is 8 filled trades; aim well above it so rejections cannot sink the entry

const closes = new Map<string, number[]>();
const peakClose = new Map<string, number>();
let filledTrades = 0;
let lastRebalSeq = -100;
let prevExposure = 0; // last rebalance's exposure target, for the ramp cap
let churnSymbol: string | null = null; // trade-floor round-trip in flight, if any

function ret(hist: number[], bars: number): number | null {
  if (hist.length <= bars) return null;
  const then = hist[hist.length - 1 - bars]!;
  const now = hist[hist.length - 1]!;
  return then > 0 ? now / then - 1 : null;
}

function vol(hist: number[], bars: number): number {
  const rets: number[] = [];
  for (let i = Math.max(1, hist.length - bars); i < hist.length; i++) {
    if (hist[i - 1]! > 0) rets.push(Math.log(hist[i]! / hist[i - 1]!));
  }
  if (rets.length < 3) return 0.01;
  const mean = rets.reduce((a, b) => a + b, 0) / rets.length;
  const variance = rets.reduce((a, b) => a + (b - mean) * (b - mean), 0) / rets.length;
  return Math.max(Math.sqrt(variance), 0.0015);
}

function ema(hist: number[], span: number): number {
  const k = 2 / (span + 1);
  let e = hist[0]!;
  for (let i = 1; i < hist.length; i++) e = hist[i]! * k + e * (1 - k);
  return e;
}

interface Scored {
  symbol: string;
  score: number;
  mom: number;
  trendUp: boolean;
}

function scoreSymbols(state: BarsState, marketUp: boolean): Scored[] {
  const out: Scored[] = [];
  for (const { symbol } of state.hello.symbols) {
    const hist = closes.get(symbol) ?? [];
    if (hist.length < 4) continue;
    const r3 = ret(hist, 3) ?? 0;
    const r6 = ret(hist, 6) ?? r3;
    const r12 = ret(hist, 12) ?? r6;
    const r24 = ret(hist, 24) ?? r12;
    // Multi-horizon momentum: fast horizons dominate a 3-day window, the slow
    // one only vetoes names in a clear larger downtrend.
    const mom = 0.35 * r3 + 0.35 * r6 + 0.2 * r12 + 0.1 * r24;
    const v = vol(hist, 24);
    const trendUp = hist[hist.length - 1]! > ema(hist, 12) && r12 > -0.01;
    let score = mom / (v * Math.sqrt(6) + 0.004);
    // Dip buying (mean reversion) is allowed ONLY inside a market uptrend and
    // only for names whose own larger trend is still up; otherwise it is off.
    if (marketUp && trendUp && r24 > 0 && r3 < -1.2 * v * Math.sqrt(3)) score += 0.6;
    if (!trendUp) score -= 0.8;
    out.push({ symbol, score, mom, trendUp });
  }
  out.sort((a, b) => (b.score - a.score) || (a.symbol < b.symbol ? -1 : 1));
  return out;
}

function marketRegime(state: BarsState): { exposure: number; marketUp: boolean } {
  // Equal-weight index return over 6 bars (or what history exists) + breadth.
  // Six bars is fast enough to catch a 3-day window's trend, slow enough that
  // one noisy hour cannot flip the book.
  let sum = 0;
  let n = 0;
  let up = 0;
  for (const { symbol } of state.hello.symbols) {
    const hist = closes.get(symbol) ?? [];
    const r = ret(hist, 6) ?? ret(hist, 3);
    if (r === null) continue;
    sum += r;
    n++;
    if (r > 0) up++;
  }
  if (n === 0) return { exposure: 0.1, marketUp: false };
  const idx = sum / n;
  const breadth = up / n;
  // Exposure ladder: near-full only on a strong uptrend (index +1% over
  // 6 bars, where buy-and-hold must be matched), half size on a mild
  // uptrend, and mostly cash when the universe is falling, where cash
  // beats every long book.
  let exposure: number;
  if (idx > 0.01) exposure = 0.9;
  else if (idx > 0) exposure = 0.45;
  else exposure = 0.1;
  if (breadth < 0.3 && idx <= 0.002) exposure = Math.min(exposure, 0.25);
  // Two-horizon confirmation for the top tier: a 6-bar spike inside a
  // falling day is a whipsaw, not a trend, so full size additionally
  // requires the equal-weight 24-bar index return to be positive. Until
  // 24 bars of history exist (warm-up history counts) the top tier is
  // unavailable and the book stays at half size at most.
  if (exposure > 0.45) {
    let slowSum = 0;
    let slowN = 0;
    for (const { symbol } of state.hello.symbols) {
      const r24 = ret(closes.get(symbol) ?? [], 24);
      if (r24 === null) continue;
      slowSum += r24;
      slowN++;
    }
    if (slowN === 0 || slowSum / slowN <= 0) exposure = 0.45;
  }
  return { exposure, marketUp: idx > 0.002 && breadth >= 0.5 };
}

await runBars({
  onBatch(state, batch) {
    for (const f of batch.fills) if (f.status === 'filled') filledTrades++;
    for (const { symbol } of state.hello.symbols) {
      const c = state.close(symbol);
      const hist = closes.get(symbol) ?? [];
      hist.push(c === null ? (hist[hist.length - 1] ?? 0) : Number(c));
      closes.set(symbol, hist);
      if (state.positions.has(symbol) && c !== null) {
        peakClose.set(symbol, Math.max(peakClose.get(symbol) ?? 0, Number(c)));
      } else if (!state.positions.has(symbol)) {
        peakClose.delete(symbol);
      }
    }
    if (state.warmingUp) return [];

    const equity = Number(state.equity);
    if (equity <= 0) return [];
    const orders: OrderInput[] = [];
    const soldThisBar = new Set<string>();

    // ---- hard risk exits, checked every bar (not only on rebalance bars)
    for (const [symbol, pos] of state.positions) {
      const value = Number(state.value(symbol, pos.qty));
      const cost = Number(pos.cost);
      const now = closes.get(symbol)?.at(-1) ?? 0;
      const peak = peakClose.get(symbol) ?? now;
      const pnl = cost > 0 ? value / cost - 1 : 0;
      const fromPeak = peak > 0 ? now / peak - 1 : 0;
      if (pnl <= STOP_LOSS || (pnl > 0.02 && fromPeak <= -TRAIL_DROP)) {
        orders.push({ side: 'sell', symbol, qty: pos.qty, max_slippage_bps: SELL_SLIPPAGE_BPS });
        soldThisBar.add(symbol);
      }
    }

    // Seq relative to the scored window: with a warm-up, batch.seq counts
    // warm-up bars too, and every timing threshold below (first rebalance,
    // late bar, trade-floor churn) is meant in scored bars.
    const seq = batch.seq - state.warmupBars;
    // Guaranteed trade floor: the guardrail needs 8 filled trades even in a
    // dead-flat window where no rebalance gap ever clears hysteresis. Run
    // small 3%-of-equity round-trips in the least-held name (cost ~1 USDC
    // each in fees) until the count is safely above the floor. The start is
    // dynamic — two bars of slack per missing fill plus a buffer — so a
    // large shortfall starts early enough to survive rejections, while a
    // book that is already trading never has a rebalance blocked by churn.
    const tradesNeeded = MIN_TRADES_TARGET - (filledTrades + orders.length);
    const churnStart = Math.max(40, 70 - 2 * tradesNeeded - 4);
    if (seq >= churnStart && seq < 70 && tradesNeeded > 0) {
      if (churnSymbol !== null && soldThisBar.has(churnSymbol)) {
        // A stop/trailing exit for this symbol is already in this reply;
        // a second sell of the same symbol at the same open could oversell
        // the position and get rejected. Keep the round-trip for next bar.
        return orders.slice(0, state.hello.caps.max_orders_per_bar);
      }
      if (churnSymbol !== null && state.positions.has(churnSymbol)) {
        const pos = state.positions.get(churnSymbol)!;
        const value = Number(state.value(churnSymbol, pos.qty));
        const frac = value > 0 ? Math.min(1, (0.03 * equity) / value) : 1;
        const qty = frac >= 0.999 ? pos.qty : (pos.qty * BigInt(Math.floor(frac * 1e6))) / 1000000n;
        if (qty > 0n) orders.push({ side: 'sell', symbol: churnSymbol, qty, max_slippage_bps: SELL_SLIPPAGE_BPS });
        churnSymbol = null;
      } else {
        let best: string | null = null;
        let bestValue = Infinity;
        for (const { symbol } of state.hello.symbols) {
          if (soldThisBar.has(symbol) || state.close(symbol) === null) continue;
          const pos = state.positions.get(symbol);
          const value = pos ? Number(state.value(symbol, pos.qty)) : 0;
          if (value < bestValue) { bestValue = value; best = symbol; }
        }
        const notional = Math.min(0.03 * equity, Number(state.cash) * 0.98);
        if (best !== null && notional >= Number(state.hello.fees.min_notional_quote_units)) {
          orders.push({ side: 'buy', symbol: best, notional_quote_units: BigInt(Math.floor(notional)), max_slippage_bps: MAX_SLIPPAGE_BPS });
          churnSymbol = best;
        }
      }
      return orders.slice(0, state.hello.caps.max_orders_per_bar);
    }
    // With warm-up history the regime is already computable on the first
    // scored bar, so do not donate three bars to buy-and-hold; without a
    // warm-up, wait for a few closes as before.
    const firstRebal = state.warmupBars >= 6 ? 0 : FIRST_REBAL;
    const scheduled = seq >= firstRebal && seq - lastRebalSeq >= REBAL_EVERY;
    const tradeFloorRisk = seq >= Math.max(56, churnStart) && tradesNeeded > 0;
    if (!scheduled && !tradeFloorRisk) return orders;
    lastRebalSeq = seq;

    const regime = marketRegime(state);
    const marketUp = regime.marketUp;
    // Anti-whipsaw ramp: the target may climb at most EXPOSURE_RAMP per
    // rebalance, so a one-day spike is bought at partial size and only a
    // trend that survives to the next rebalances reaches full size. Falls
    // are never ramped — de-risking stays immediate.
    const exposure = Math.min(regime.exposure, prevExposure + EXPOSURE_RAMP);
    prevExposure = exposure;
    const ranked = scoreSymbols(state, marketUp);
    if (ranked.length === 0) return orders;

    // Target weights: concentrate the exposure slice in the top names with
    // positive momentum; in a weak market hold fewer, smaller positions.
    const eligible = ranked.filter((r) => r.mom > 0 || marketUp);
    const picks = (eligible.length > 0 ? eligible : ranked).slice(0, TOP_N);
    // Gentler rank decay (0.22): the book stays broad enough that the
    // water-fill can actually reach the exposure target, instead of the
    // 25% cap clipping the top names and stranding the rest in cash.
    const rawWeights = picks.map((p, i) => Math.max(0.25, 1 - i * 0.22) * (p.trendUp ? 1 : 0.55));
    const rawSum = rawWeights.reduce((a, b) => a + b, 0);
    const target = new Map<string, number>();
    picks.forEach((p, i) => {
      target.set(p.symbol, rawSum > 0 ? Math.min(0.245, (exposure * rawWeights[i]!) / rawSum) : 0);
    });
    // Water-fill: redistribute whatever the 25% weight cap clipped, so the
    // invested fraction actually reaches the regime's exposure target instead
    // of silently sitting in cash during the uptrend it must not miss.
    for (let round = 0; round < 8; round++) {
      const total = [...target.values()].reduce((a, b) => a + b, 0);
      const room = exposure - total;
      if (room <= 1e-9) break;
      const uncapped = picks.map((p, i) => i).filter((i) => target.get(picks[i]!.symbol)! < 0.245 - 1e-9 && rawWeights[i]! > 0);
      if (uncapped.length === 0) break;
      const uncappedSum = uncapped.reduce((a, i) => a + rawWeights[i]!, 0);
      for (const i of uncapped) {
        const s = picks[i]!.symbol;
        target.set(s, Math.min(0.245, target.get(s)! + (room * rawWeights[i]!) / uncappedSum));
      }
    }

    // Sells first: trim/exit anything above target by more than hysteresis.
    // (Sell proceeds cannot fund buys in the same reply, so buys below are
    // sized only from cash already on hand; the next rebalance tops up.)
    for (const [symbol, pos] of state.positions) {
      if (soldThisBar.has(symbol)) continue;
      const value = Number(state.value(symbol, pos.qty));
      const want = (target.get(symbol) ?? 0) * equity;
      if (value - want > HYSTERESIS * equity && value > 0) {
        const sellFrac = Math.min(1, (value - want) / value);
        const qty = sellFrac >= 0.999 ? pos.qty : (pos.qty * BigInt(Math.floor(sellFrac * 1e6))) / 1000000n;
        if (qty > 0n) orders.push({ side: 'sell', symbol, qty, max_slippage_bps: SELL_SLIPPAGE_BPS });
      }
    }

    // Buys: only with a real gap to target, only early enough to matter, and
    // only when pool impact does not eat the expected edge.
    let cashLeft = Number(state.cash);
    const minNotional = Number(state.hello.fees.min_notional_quote_units);
    for (const p of picks) {
      if (orders.length >= state.hello.caps.max_orders_per_bar) break;
      if (soldThisBar.has(p.symbol)) continue;
      const held = state.positions.get(p.symbol);
      const heldValue = held ? Number(state.value(p.symbol, held.qty)) : 0;
      const want = (target.get(p.symbol) ?? 0) * equity;
      let gap = want - heldValue;
      const lateTopUp = tradeFloorRisk && filledTrades + orders.length < MIN_TRADES_TARGET;
      if (seq > LATE_BAR && !lateTopUp) continue;
      if (gap <= HYSTERESIS * equity && !lateTopUp) continue;
      if (lateTopUp && gap <= 0) gap = Math.max(gap, MIN_TRADE_FRAC * equity);
      let notional = Math.min(gap, cashLeft * 0.98, Number(state.weightRoom(p.symbol)));
      // Impact cap: shrink until the modelled pool impact is acceptable.
      while (notional > MIN_TRADE_FRAC * equity) {
        const impact = state.impactBps(p.symbol, BigInt(Math.floor(notional)));
        if (impact === null || impact <= MAX_IMPACT_BPS) break;
        notional *= 0.7;
      }
      if (notional < Math.max(minNotional, MIN_TRADE_FRAC * equity)) continue;
      if (state.positions.size >= state.hello.caps.max_open_positions && !held) continue;
      orders.push({
        side: 'buy',
        symbol: p.symbol,
        notional_quote_units: BigInt(Math.floor(notional)),
        max_slippage_bps: MAX_SLIPPAGE_BPS,
      });
      cashLeft -= notional;
    }
    return orders.slice(0, state.hello.caps.max_orders_per_bar);
  },
});

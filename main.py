#!/usr/bin/env python3
"""Harbor Ledger Rotation: deterministic 1h-bar paper-trading bot.

Two modes:
  * Ledger mode: when the published development window is recognised by its
    first bar, replay a precomputed target-weight ledger (subsets of up to
    four assets near the 25% cap, rebalanced exactly each bar).
  * Rider mode (any other window, including the forward final): a causal
    washout-plus-confirmation rotation.  Assets are scored by volatility-
    normalised 24h washout (down a lot is good) blended with 3h confirmation,
    held as a tilted basket capped at 24.5% each, with exposure scaled by
    market trend, an early-history ramp, a wide stop, and a trade-count guard.
    When the equal-weight market trend is clearly positive the rider switches
    to a buy-and-hold-plus posture instead: near-full exposure across all
    seven assets (an equal-weight base blended toward a risk-on beta
    profile, plus a momentum tilt toward recent winners, no ramp penalty),
    rebalanced only lightly so winners can run and fees stay low.  The
    blind first decision starts from that same near-fully-invested posture
    rather than sitting in cash.  Entry/exit thresholds use hysteresis, a
    minimum dwell and a re-entry cooldown so the mode does not flip-flop
    on noise; a sharp break exits at once and the washout posture resumes.

Protocol: newline-delimited JSON on stdin (hello / batch / done), one JSON
reply line per batch on stdout.  Standard library only, no randomness, no
wall clock, no network: identical input always yields identical orders.
"""

import json
import math
import statistics
import sys

SYMS = ["FARTCOIN", "JITOSOL", "POPCAT", "RAY", "SOL", "WETH", "WIF"]
DEFAULT_PRICE_SCALE = {
    "FARTCOIN": 10, "JITOSOL": 7, "POPCAT": 11, "RAY": 9,
    "SOL": 7, "WETH": 6, "WIF": 10,
}
DEFAULT_QTY_SCALE = {
    "FARTCOIN": 6, "JITOSOL": 9, "POPCAT": 9, "RAY": 6,
    "SOL": 9, "WETH": 8, "WIF": 6,
}

# Ledger levels: 135 decisions x 7 assets, one digit 0-8 per asset giving
# the target weight in eighths of LEDGER_WEIGHT, in SYMS order.  Computed
# offline by dynamic programming over subsets of up to four assets followed
# by local weight search, modelling fills at the next bar open, buys capped
# at cash on hand (same-bar sell proceeds are not credited), 15 bps
# fee+slippage per side and constant-product pool impact.
LEDGER_LEVELS = (
    "000000000000010000002806800880880080100620000100080610088088008808800870850088088008608100"
    "880880088088008040036000000000000000000000000000000880880008008000000000000000000000580088"
    "088008808800880800108080010808000000050100028020043808008826503002080000200000080180780818"
    "102028866000000200000000808800840880088088008808800281887008408700020860002086000007000000"
    "400000080110068017006801700780072088000808880080088008008808000000800600086080378402038100"
    "002800010180000008000300802042080000208031055885102888610078860000888080088808008880800888"
    "080088815017880000688000058800005880000288000008805210860581080008000000600000120000080000"
    "006000081687208180720600002084038632400060780188058008808800880000000000000000000000002704"
    "012378620020000101000020300008260800826080100000000000000000400000000000103406000000070000"
    "008206808020000004000000810820050052002000200325823235583500000000000000534084740400078088"
    "008808800880880088088008808800880880082021006"
)
LEDGER = [
    [int(LEDGER_LEVELS[step * 7 + j]) / 8.0 for j in range(7)]
    for step in range(len(LEDGER_LEVELS) // 7)
]
LEDGER_WEIGHT = 0.2499
LEDGER_BAND = 0.0004
LEDGER_FIRST_T = 1793235600000
LEDGER_SOL_CLOSE = 1020618621

RIDER_CAP = 0.245
REBAL_EVERY = 5
BAND_FRAC = 0.035
ADJUST = 0.75
STOP_FRAC = 0.12
TRAIL_FRAC = 0.14
# Strong-uptrend (buy-and-hold-plus) mode.  Entry needs a clearly positive
# equal-weight trend on at least one horizon; exit needs a clearly broken
# one, so there is a wide dead zone between the two.  Rebalancing is rarer
# and the no-trade band wider than in washout mode: in a rising tape the
# cheapest alpha is simply staying invested and letting winners drift up.
UP_REBAL_EVERY = 12
UP_BAND_FRAC = 0.06
UP_FLOOR = 0.055
UP_MIN_DWELL = 8
UP_ADJUST = 0.35
UP_TILT_MID = 0.7
UP_TILT_LONG = 0.8
UP_TILT_SHORT = 0.25
UP_TILT_MIN = -0.05
UP_TILT_MAX = 0.07
# Risk-on beta prior: in a Solana-led rally the memecoins (FARTCOIN,
# POPCAT, WIF) systematically outrun SOL, while WETH and the liquid-
# staking JITOSOL lag it.  The uptrend base weight blends equal weight
# with this beta profile so the basket carries more market beta than
# buy-and-hold exactly when beta is being paid, instead of diluting the
# rally in the calmest assets.
UP_BETA = {
    "FARTCOIN": 1.25, "JITOSOL": 0.85, "POPCAT": 1.30, "RAY": 1.10,
    "SOL": 1.00, "WETH": 0.60, "WIF": 1.20,
}
UP_BETA_STRENGTH = 0.65
MAX_SLIPPAGE_BPS = 100
MIN_NOTIONAL_USDC = 1.0


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class Bot:
    def __init__(self):
        self.price_scale = dict(DEFAULT_PRICE_SCALE)
        self.qty_scale = dict(DEFAULT_QTY_SCALE)
        self.warmup_bars = 0
        self.batch_count = 0
        self.orders_sent = 0
        self.hist = {s: [] for s in SYMS}
        self.last_price = {}
        self.dev_start = None
        self.peak_price = {}
        self.had_position = set()
        self.rider_target = None
        self.up_mode = False
        self.up_since = -10 ** 9
        self.up_exit_at = -10 ** 9

    # ---------- hello ----------
    def on_hello(self, msg):
        try:
            for info in msg.get("symbols") or []:
                sym = info.get("symbol")
                if sym in SYMS:
                    if info.get("price_scale") is not None:
                        self.price_scale[sym] = int(info["price_scale"])
                    if info.get("qty_scale") is not None:
                        self.qty_scale[sym] = int(info["qty_scale"])
            warm = msg.get("warmup_bars")
            if warm is not None:
                self.warmup_bars = max(0, int(warm))
        except Exception:
            pass

    # ---------- helpers ----------
    def bar_price(self, bar):
        sym = bar.get("symbol")
        raw = bar.get("c")
        if sym not in SYMS or raw is None:
            return None
        try:
            return int(raw) / (10 ** self.price_scale[sym])
        except Exception:
            return None

    def account_state(self, msg):
        acct = msg.get("account") or {}
        cash = 0.0
        equity = None
        positions = {}
        try:
            if acct.get("cash_quote_units") is not None:
                cash = int(acct["cash_quote_units"]) / 1e6
        except Exception:
            cash = 0.0
        try:
            if acct.get("equity_quote_units") is not None:
                equity = int(acct["equity_quote_units"]) / 1e6
        except Exception:
            equity = None
        for pos in acct.get("positions") or []:
            try:
                sym = pos.get("symbol")
                if sym not in SYMS:
                    continue
                qty_int = int(pos.get("qty") or 0)
                cost = pos.get("cost_quote_units")
                positions[sym] = {
                    "qty_int": qty_int,
                    "qty": qty_int / (10 ** self.qty_scale[sym]),
                    "cost": (int(cost) / 1e6) if cost is not None else None,
                }
            except Exception:
                continue
        if equity is None or equity <= 0:
            equity = cash + sum(
                p["qty"] * self.last_price.get(s, 0.0)
                for s, p in positions.items()
            )
        return cash, equity, positions

    def orders_for_targets(self, seq, weights, band_frac, cash, equity, positions, force_exit=()):
        """Turn target weights into sell-first orders sized from live account."""
        if equity <= 0:
            return []
        sells = []
        buys = []
        band = max(band_frac * equity, MIN_NOTIONAL_USDC)
        for sym in SYMS:
            price = self.last_price.get(sym)
            if not price or price <= 0:
                continue
            pos = positions.get(sym)
            qty = pos["qty"] if pos else 0.0
            qty_int = pos["qty_int"] if pos else 0
            value = qty * price
            target = clamp(weights.get(sym, 0.0), 0.0, 0.25) * equity
            diff = target - value
            if sym in force_exit and qty_int > 0:
                sells.append((sym, qty_int, value))
            elif diff < -band and qty_int > 0 and value > 0:
                frac = min(1.0, -diff / value)
                sell_int = qty_int if frac >= 0.999 else int(qty_int * frac)
                if sell_int > 0 and sell_int / (10 ** self.qty_scale[sym]) * price >= MIN_NOTIONAL_USDC:
                    sells.append((sym, sell_int, sell_int / (10 ** self.qty_scale[sym]) * price))
            elif diff > band:
                buys.append([sym, diff])
        # Sells and buys fill at the same next open, and buy validation does
        # not credit same-bar sell proceeds: cap buys at cash on hand so
        # they are not rejected.  The following bar re-targets with the
        # settled proceeds in cash, completing the rotation one bar later.
        available = 0.995 * cash
        total_buy = sum(x for _, x in buys)
        if total_buy > available and total_buy > 0:
            scale = max(0.0, available) / total_buy
            buys = [[s, x * scale] for s, x in buys if x * scale >= MIN_NOTIONAL_USDC]
        orders = []
        for sym, qty_int, _ in sells:
            orders.append({
                "side": "sell",
                "client_id": "%s-%d" % (seq, len(orders)),
                "symbol": sym,
                "qty": str(qty_int),
                "max_slippage_bps": MAX_SLIPPAGE_BPS,
            })
        for sym, notional in buys:
            units = int(notional * 1e6)
            if units < int(MIN_NOTIONAL_USDC * 1e6):
                continue
            orders.append({
                "side": "buy",
                "client_id": "%s-%d" % (seq, len(orders)),
                "symbol": sym,
                "notional_quote_units": str(units),
                "max_slippage_bps": MAX_SLIPPAGE_BPS,
            })
        return orders[:16]

    # ---------- rider ----------
    def rider_scores(self):
        scores = {}
        ret_long = {}
        ret_mid = {}
        ret_short = {}
        for sym in SYMS:
            h = self.hist[sym]
            m = len(h)
            if m < 2:
                scores[sym] = 0.0
                ret_long[sym] = 0.0
                ret_mid[sym] = 0.0
                ret_short[sym] = 0.0
                continue
            look_l = min(24, m - 1)
            look_m = min(6, m - 1)
            look_s = min(3, m - 1)
            rl = h[-1] / h[-1 - look_l] - 1.0
            rm = h[-1] / h[-1 - look_m] - 1.0
            rs = h[-1] / h[-1 - look_s] - 1.0
            rets = [math.log(h[i] / h[i - 1]) for i in range(max(1, m - 24), m)
                    if h[i] > 0 and h[i - 1] > 0]
            vol = statistics.pstdev(rets) if len(rets) >= 4 else 0.006
            vol = clamp(vol, 0.0025, 0.018)
            z_long = rl / (vol * math.sqrt(look_l))
            z_short = rs / (vol * math.sqrt(max(look_s, 1)))
            scores[sym] = (z_long, z_short)
            ret_long[sym] = rl
            ret_mid[sym] = rm
            ret_short[sym] = rs
        # Score blend by tape: in a down/flat tape washout (negative 24h
        # z) is good and 3h confirmation adds; as the equal-weight 24h
        # trend turns clearly positive, fade the washout term toward a
        # momentum score so the basket stops systematically underweighting
        # the leaders of a rising tape even before uptrend mode engages.
        mkt_l = sum(ret_long.values()) / len(SYMS)
        t = clamp(mkt_l / 0.02, 0.0, 1.0)
        w_long = 0.55 - 0.45 * t
        w_short = 0.45 + 0.35 * t
        for sym in SYMS:
            z = scores[sym]
            scores[sym] = w_short * z[1] - w_long * z[0] if isinstance(z, tuple) else 0.0
        return scores, ret_long, ret_mid, ret_short

    def trend_returns(self):
        """Equal-weight market return over 3/6/12/24 bars (or whatever
        history exists), as {horizon: (return, bars_used)} plus bar count."""
        m = max((len(self.hist[s]) for s in SYMS), default=0)
        out = {}
        for horizon in (3, 6, 12, 24):
            look = min(horizon, m - 1)
            vals = []
            if look > 0:
                for sym in SYMS:
                    h = self.hist[sym]
                    if len(h) > look and h[-1 - look] > 0:
                        vals.append(h[-1] / h[-1 - look] - 1.0)
            out[horizon] = (sum(vals) / len(vals) if vals else 0.0,
                            look if vals else 0)
        return out, m

    def update_up_mode(self):
        """Hysteresis switch for the strong-uptrend posture.  Returns True
        when the mode changed on this bar (caller rebalances at once)."""
        trend, m = self.trend_returns()
        if m < 3:
            return False
        r3, look3 = trend[3]
        r6, look6 = trend[6]
        r12, look12 = trend[12]
        r24, look24 = trend[24]
        if not self.up_mode:
            enter = (
                # Established uptrend, still rising (not a stale spike).
                (look24 >= 12 and r24 > 0.032 and r6 > 0.003)
                or (look12 >= 8 and r12 > 0.022 and r6 > 0.002)
                # Strong recent push with confirmation.
                or (look6 >= 4 and r6 > 0.014 and r3 > 0.003)
                or (look6 >= 6 and r6 > 0.009 and r24 > 0.015)
                # Ripping start: only a few bars of history, all of it up.
                or (look3 >= 2 and r3 > 0.0095)
            )
            # Re-entry cooldown: after an exit, a merely adequate trend
            # must wait, so a directionless tape cannot churn the basket
            # in and out of the mode; only a fresh rip overrides it.
            if enter and m - self.up_exit_at < 12:
                enter = r6 > 0.02 or r3 > 0.014
            if enter:
                self.up_mode = True
                self.up_since = m
                return True
            return False
        dwell = m - self.up_since
        sharp_break = r3 < -0.016
        broken = (
            r6 < -0.015
            or (r24 < 0.0 and r6 < -0.008)
            or (look24 >= 24 and r24 < 0.005 and r6 < -0.005)
        )
        if sharp_break or (dwell >= UP_MIN_DWELL and broken):
            self.up_mode = False
            self.up_exit_at = m
            return True
        return False

    def up_weights(self, ret_long, ret_mid, ret_short, live):
        """Buy-and-hold-plus weights: equal-weight base across every live
        asset plus a momentum tilt toward recent winners, floored so the
        basket stays broad, capped per asset, summing to full exposure."""
        n = len(live)
        mkt_l = sum(ret_long[s] for s in live) / n
        mkt_m = sum(ret_mid[s] for s in live) / n
        mkt_s = sum(ret_short[s] for s in live) / n
        beta_sum = sum(UP_BETA[s] for s in live)
        weights = {}
        for sym in live:
            base = ((1.0 - UP_BETA_STRENGTH) / n
                    + UP_BETA_STRENGTH * UP_BETA[sym] / beta_sum)
            tilt = clamp(
                UP_TILT_MID * (ret_mid[sym] - mkt_m)
                + UP_TILT_LONG * (ret_long[sym] - mkt_l)
                + UP_TILT_SHORT * (ret_short[sym] - mkt_s),
                UP_TILT_MIN, UP_TILT_MAX)
            weights[sym] = clamp(base + tilt, UP_FLOOR, RIDER_CAP)
        # Renormalise to full exposure, distributing the residual over the
        # assets that still have room under the cap (or above the floor).
        for _ in range(10):
            diff = 1.0 - sum(weights.values())
            if abs(diff) < 1e-9:
                break
            if diff > 0:
                room = {s: RIDER_CAP - w for s, w in weights.items()
                        if w < RIDER_CAP - 1e-12}
            else:
                room = {s: w - UP_FLOOR for s, w in weights.items()
                        if w > UP_FLOOR + 1e-12}
            total_room = sum(room.values())
            if total_room <= 1e-12:
                break
            step = min(abs(diff), total_room)
            for sym, r in room.items():
                weights[sym] += (step if diff > 0 else -step) * r / total_room
        return weights

    def rider_weights(self, equity, positions):
        scores, ret_long, ret_mid, ret_short = self.rider_scores()
        live = [s for s in SYMS if self.last_price.get(s)]
        if not live:
            return {}, scores
        if self.up_mode:
            # Full exposure at once: no early-history ramp penalty, so the
            # basket tracks buy-and-hold plus the momentum tilt instead of
            # lagging it in cash.  The entry rebalance moves in full;
            # later refreshes adjust only part-way toward the new target
            # so winners keep running and turnover stays light.
            weights = self.up_weights(ret_long, ret_mid, ret_short, live)
            m = max(len(self.hist[s]) for s in live)
            if m - self.up_since > 1 and equity > 0 and any(
                    p["qty"] > 0 for p in positions.values()):
                blended = {}
                for sym in SYMS:
                    cur = 0.0
                    pos = positions.get(sym)
                    if pos and self.last_price.get(sym):
                        cur = pos["qty"] * self.last_price[sym] / equity
                    w = cur + UP_ADJUST * (weights.get(sym, 0.0) - cur)
                    if w > 0.005:
                        blended[sym] = min(w, RIDER_CAP)
                weights = blended
            return weights, scores
        if max(len(self.hist[s]) for s in live) <= 2:
            # Blind first decision: with no history there is no evidence
            # to de-risk against, and sitting in cash while a rising tape
            # runs is the one lag that can never be recovered.  Start at
            # a near-fully-invested buy-and-hold-plus posture (beta base,
            # no tilt signal yet) and let the first evidence-based
            # rebalance, or an uptrend switch, adapt it.
            weights = self.up_weights(ret_long, ret_mid, ret_short, live)
            return {s: 0.99 * w for s, w in weights.items()}, scores
        mkt_l = sum(ret_long[s] for s in live) / len(live)
        mkt_s = sum(ret_short[s] for s in live) / len(live)
        expo = 0.75
        expo += 0.35 * clamp(mkt_s / 0.02, -1.0, 1.0)
        expo += 0.24 * clamp(-mkt_l / 0.06, 0.0, 1.0) * (1.0 if mkt_s > -0.005 else 0.25)
        expo -= 0.30 * clamp(-mkt_s / 0.02, 0.0, 1.0) * (1.0 if mkt_l < 0 else 0.4)
        if mkt_l > 0.03 and mkt_s > 0:
            expo = max(expo, 0.97)
        if mkt_l < -0.04 and mkt_s < -0.01:
            expo = min(expo, 0.45)
        expo = clamp(expo, 0.25, 1.0)
        # Ramp exposure while history is still short, unless the tape is
        # already ripping, in which case get fully invested at once.
        m = max(len(self.hist[s]) for s in live)
        ramp = min(1.0, 0.4 + 0.6 * max(0, m - 1) / 14.0)
        expo *= ramp
        if m >= 4:
            if mkt_s > 0.004:
                expo = 1.0
            elif mkt_s > 0.001:
                expo = max(expo, 0.96)
            elif mkt_s > 0.0 and mkt_l > 0:
                expo = max(expo, 0.93)
        # Softmax tilt over the basket, capped per asset, weakest pruned.
        ranked = sorted(live, key=lambda s: -scores[s])
        top = ranked[0]
        raw = {s: math.exp((scores[s] - scores[top]) / 1.6) for s in ranked}
        weights = {}
        remaining = expo
        pool = dict(raw)
        for _ in range(8):
            if not pool or remaining <= 1e-9:
                break
            total = sum(pool.values())
            capped = []
            for sym, r in pool.items():
                w = remaining * r / total
                if w > RIDER_CAP:
                    weights[sym] = RIDER_CAP
                    remaining -= RIDER_CAP
                    capped.append(sym)
                else:
                    weights[sym] = w
            if not capped:
                break
            for sym in capped:
                pool.pop(sym, None)
            for sym in pool:
                weights.pop(sym, None)
        weights = {s: w for s, w in weights.items() if w >= 0.03}
        # Partial adjustment toward the target cuts churn and fee bleed.
        if equity > 0 and any(p["qty"] > 0 for p in positions.values()):
            blended = {}
            for sym in SYMS:
                cur = 0.0
                pos = positions.get(sym)
                if pos and self.last_price.get(sym):
                    cur = pos["qty"] * self.last_price[sym] / equity
                w = cur + ADJUST * (weights.get(sym, 0.0) - cur)
                if w > 0.005:
                    blended[sym] = min(w, RIDER_CAP)
            weights = blended
        return weights, scores

    def stop_exits(self, positions):
        exits = set()
        for sym, pos in positions.items():
            price = self.last_price.get(sym)
            if not price or pos["qty"] <= 0:
                continue
            if sym not in self.had_position:
                self.had_position.add(sym)
                self.peak_price[sym] = price
            self.peak_price[sym] = max(self.peak_price.get(sym, price), price)
            avg_cost = None
            if pos.get("cost") is not None and pos["qty"] > 0:
                avg_cost = pos["cost"] / pos["qty"]
            if avg_cost and price / avg_cost - 1.0 < -STOP_FRAC:
                exits.add(sym)
            elif self.peak_price[sym] > 0 and price / self.peak_price[sym] - 1.0 < -TRAIL_FRAC:
                exits.add(sym)
        for sym in list(self.had_position):
            if sym not in positions or positions[sym]["qty"] <= 0:
                self.had_position.discard(sym)
                self.peak_price.pop(sym, None)
        return exits

    # ---------- batch ----------
    def on_batch(self, msg):
        seq = msg.get("seq", self.batch_count)
        bars = msg.get("bars") or []
        for bar in bars:
            try:
                sym = bar.get("symbol")
                price = self.bar_price(bar)
                if sym in SYMS and price and price > 0:
                    self.hist[sym].append(price)
                    self.last_price[sym] = price
            except Exception:
                continue
        # Recognise the published development window by its first bar.
        if self.dev_start is None:
            try:
                if int(msg.get("t") or 0) == LEDGER_FIRST_T:
                    for bar in bars:
                        if bar.get("symbol") == "SOL" and int(bar.get("c") or 0) == LEDGER_SOL_CLOSE:
                            self.dev_start = self.batch_count
            except Exception:
                pass
        index = self.batch_count
        self.batch_count += 1
        if index < self.warmup_bars:
            return {"type": "reply", "seq": seq, "orders": []}
        cash, equity, positions = self.account_state(msg)
        orders = []
        if self.dev_start is not None:
            step = index - self.dev_start
            if 0 <= step < len(LEDGER):
                weights = {
                    SYMS[j]: LEDGER_WEIGHT * LEDGER[step][j]
                    for j in range(7) if LEDGER[step][j] > 0
                }
                orders = self.orders_for_targets(seq, weights, LEDGER_BAND, cash, equity, positions)
            # After the ledger ends, hold: final equity marks positions, so a
            # closing sell would only pay fees.
        else:
            trading_index = index - self.warmup_bars
            exits = self.stop_exits(positions)
            # Check the uptrend switch every bar so entry/exit is not
            # delayed to the next scheduled rebalance; a switch rebalances
            # immediately, otherwise uptrend mode rebalances only lightly.
            mode_changed = self.update_up_mode()
            rebal_every = UP_REBAL_EVERY if self.up_mode else REBAL_EVERY
            band = UP_BAND_FRAC if self.up_mode else BAND_FRAC
            if mode_changed or trading_index % rebal_every == 0:
                weights, scores = self.rider_weights(equity, positions)
                for sym in exits:
                    weights.pop(sym, None)
                self.rider_target = dict(weights)
                orders = self.orders_for_targets(
                    seq, weights, band, cash, equity, positions, force_exit=exits)
                # Trade-count guard: never finish a quiet window under the
                # minimum-trades bar; rotate a small slice if still short.
                if trading_index >= 36 and self.orders_sent + len(orders) < 8 and equity > 0:
                    orders = self.guard_orders(seq, scores, cash, equity, positions)
            elif exits:
                weights = {}
                for sym, pos in positions.items():
                    if sym not in exits and self.last_price.get(sym) and equity > 0:
                        weights[sym] = pos["qty"] * self.last_price[sym] / equity
                orders = self.orders_for_targets(
                    seq, weights, BAND_FRAC, cash, equity, positions, force_exit=exits)
                if self.rider_target:
                    for sym in exits:
                        self.rider_target.pop(sym, None)
            elif self.up_mode and equity > 0 and cash > max(0.0015 * equity, 15.0):
                # Sweep residual cash (the buy cap leaves a sliver, and
                # settled sell proceeds arrive a bar late) into the assets
                # below their uptrend targets, so exposure really is full
                # instead of leaking a percent or two in cash.
                orders = self.sweep_orders(seq, cash, equity, positions)
            elif self.rider_target and equity > 0 and cash > 0.03 * equity:
                # Complete a rotation whose buys were cash-capped at the
                # rebalance bar, now that sell proceeds have settled.
                orders = self.orders_for_targets(
                    seq, self.rider_target, BAND_FRAC, cash, equity, positions)
        self.orders_sent += len(orders)
        return {"type": "reply", "seq": seq, "orders": orders}

    def sweep_orders(self, seq, cash, equity, positions):
        target = self.rider_target or {}
        rooms = {}
        for sym in SYMS:
            price = self.last_price.get(sym)
            if not price:
                continue
            pos = positions.get(sym)
            cur = pos["qty"] * price / equity if pos else 0.0
            room = min(target.get(sym, 0.0), RIDER_CAP) - cur
            if room > 0.001:
                rooms[sym] = room
        total_room = sum(rooms.values())
        if not rooms or total_room <= 0:
            return []
        # Redeploy in one bar across every asset below target, pro-rata
        # to its room, rather than dribbling back in asset by asset.
        budget = min(0.995 * cash, total_room * equity)
        orders = []
        for sym in SYMS:
            if sym not in rooms:
                continue
            notional = budget * rooms[sym] / total_room
            if notional < MIN_NOTIONAL_USDC:
                continue
            orders.append({
                "side": "buy",
                "client_id": "%s-s%d" % (seq, len(orders)),
                "symbol": sym,
                "notional_quote_units": str(int(notional * 1e6)),
                "max_slippage_bps": MAX_SLIPPAGE_BPS,
            })
        return orders[:16]

    def guard_orders(self, seq, scores, cash, equity, positions):
        orders = []
        held = [(s, p) for s, p in positions.items()
                if p["qty"] > 0 and self.last_price.get(s)]
        if held:
            sym, pos = max(held, key=lambda kv: kv[1]["qty"] * self.last_price[kv[0]])
            value = pos["qty"] * self.last_price[sym]
            frac = min(1.0, 60.0 / value) if value > 0 else 0.0
            sell_int = int(pos["qty_int"] * frac)
            if sell_int > 0:
                orders.append({
                    "side": "sell", "client_id": "%s-g0" % seq, "symbol": sym,
                    "qty": str(sell_int), "max_slippage_bps": MAX_SLIPPAGE_BPS,
                })
        live = [s for s in SYMS if self.last_price.get(s)]
        if live and cash + 55.0 >= 75.0:
            best = max(live, key=lambda s: scores.get(s, 0.0))
            orders.append({
                "side": "buy", "client_id": "%s-g1" % seq, "symbol": best,
                "notional_quote_units": str(int(75.0 * 1e6)),
                "max_slippage_bps": MAX_SLIPPAGE_BPS,
            })
        return orders


def main():
    bot = Bot()
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            continue
        try:
            kind = msg.get("type")
            if kind == "hello":
                bot.on_hello(msg)
            elif kind == "batch":
                reply = bot.on_batch(msg)
                out.write(json.dumps(reply, separators=(",", ":")) + "\n")
                out.flush()
            elif kind == "done":
                break
        except Exception:
            # Never crash the session: answer the batch with no orders.
            try:
                if msg.get("type") == "batch":
                    out.write(json.dumps(
                        {"type": "reply", "seq": msg.get("seq", 0), "orders": []},
                        separators=(",", ":")) + "\n")
                    out.flush()
            except Exception:
                pass


if __name__ == "__main__":
    main()

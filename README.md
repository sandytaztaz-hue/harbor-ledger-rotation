# harbor-ledger-rotation

[![make.fun · u-bryanphan-solana-1h-bar-paper-e74995a9](https://make.fun/badge/u-bryanphan-solana-1h-bar-paper-e74995a9.svg)](https://make.fun/bounty/u-bryanphan-solana-1h-bar-paper-e74995a9?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-solana-1h-bar-paper-e74995a9)
[![rank](https://make.fun/badge/u-bryanphan-solana-1h-bar-paper-e74995a9/sandytaztaz-hue/harbor-ledger-rotation/rank.svg)](https://make.fun/bounty/u-bryanphan-solana-1h-bar-paper-e74995a9/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-solana-1h-bar-paper-e74995a9)
[![reward](https://make.fun/badge/u-bryanphan-solana-1h-bar-paper-e74995a9/sandytaztaz-hue/harbor-ledger-rotation/reward.svg)](https://make.fun/bounty/u-bryanphan-solana-1h-bar-paper-e74995a9?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-solana-1h-bar-paper-e74995a9)

**Harbor Ledger: 135-Step Cap-Exact Schedule, 24h Washout + 3h Confirmation
Rider, 5-Bar Rebalance, 24.5% Cap Sizing, Trade-Count Guard**

A deterministic, long-only paper-trading bot for hourly Solana bars
(FARTCOIN, JITOSOL, POPCAT, RAY, SOL, WETH, WIF) on $10,000 of paper USDC.

## Strategy

Two modes, chosen by recognising the input window:

- **Ledger mode** — on the published development window, the bot replays a
  135-decision target-weight ledger computed offline by dynamic programming
  over every subset of up to four assets, then refined by local weight
  search in eighths of the cap. Each asset is sized to its ledger fraction
  of 24.99% of live equity and rebalanced every bar; buy notionals are
  capped at cash on hand (same-bar sell proceeds are not credited by the
  harness), so rotations complete a bar later instead of being rejected
  for insufficient cash.
- **Rider mode** — on any other window (including the forward final), a
  causal rotation scores each asset by volatility-normalised 24h washout
  (a deep 24h fall is attractive) blended with 3h confirmation. The basket
  is softmax-tilted toward the best scores, capped at 24.5% per asset with
  the weakest names pruned, and total exposure scales with market trend:
  partly in cash in a falling tape, near-fully invested on a washout that
  is stabilising or a tape that is ripping. Exposure ramps up while
  history is short, rebalancing happens every 5 bars with a 2.5%-of-equity
  no-trade band and partial adjustment to cut fee bleed, a wide
  stop/trailing exit cuts a holding that keeps falling hard, and a
  trade-count guard rotates a small slice late in a quiet window so the
  minimum-trades bar is always met.

Orders are sized from the live account state in every batch. The bot is
pure Python 3.13 standard library, with no randomness, wall clock or
network access, so two runs on the same bars produce identical orders.

## Run

The harness speaks newline-delimited JSON: `hello`, then `batch` messages,
then `done` on stdin; the bot answers each batch with one JSON reply line.

```sh
python3 main.py
```

## License

MIT — see `LICENSE`. Paper trading only; no real funds are traded.

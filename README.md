# Spot Monitor Runner

Scheduled spot position monitor and scanner running on GitHub Actions.

## Modes
- `public-check`: verifies public exchange ticker connectivity against open positions in `state/state.json`.
- `observe`: read-only verification against private account balances and resting stop orders (places zero orders).
- `live`: manages open positions (checks stop orders, executes target exits) and runs the hourly scan while respecting `PAUSE_NEW_ENTRIES`.

## State persistence
- Small runtime state (`state.json`, `banned.json`, `watchlist.json`, `PAUSE_NEW_ENTRIES`, `ENABLED`, `heartbeat.log`) lives on the `state` branch.
- Candle/daily caches are persisted via `actions/cache` and rebuilt from `seed/daily_seed.npz.xz` on cache miss.

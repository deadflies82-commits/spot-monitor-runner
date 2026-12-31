# Spot Monitor Runner

Scheduled spot position monitor and scanner running on GitHub Actions.

## Modes
- `public-check`: verifies public exchange ticker connectivity against open positions.
- `observe`: read-only verification against private account balances and resting stop orders (places zero orders).
- `live`: manages open positions (checks stop orders, executes target exits) and runs the hourly scan while respecting `PAUSE_NEW_ENTRIES`. Requires the encrypted `ENABLED` control to be `live`.

## State persistence
- The `state` branch contains only AES-256-GCM encrypted runtime files (`*.enc`).
- Each file uses a random 12-byte nonce. Format: `SPOT-AESGCM-1` followed by a zero byte, the nonce, and ciphertext with authentication tag. The prefix and the plaintext filename are authenticated as associated data.
- The URL-safe base64 key is stored in the GitHub Actions secret `STATE_KEY`.
- `run_private.py` decrypts into a temporary private directory, runs one pass, and commits only encrypted files.
- Runs are skipped when the previous accepted run started less than 180 seconds ago.
- Encrypted market data caches are stored via `actions/cache` and rebuilt from public data on a cache miss.

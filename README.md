# agy-proxy

Local fill-first multi-account pool manager for the Antigravity CLI (`agy`).

## Scope & Disclaimer

`agy-proxy` is built solely to manage a local pool of your own accounts so you do not have to log out and switch accounts manually as quota resets or cools down.

- **No Antigravity reverse proxy / API conversion**: `agy-proxy` does not convert Antigravity into an OpenAI, Anthropic, or other third-party API, and does not expose or redistribute Antigravity to external tools or third-party clients. It listens on loopback (`127.0.0.1`) for the official `agy` CLI (`CLOUD_CODE_URL`) and passes raw requests through verbatim, swapping only the active account's OAuth bearer token and project ID.
- **No intent to violate Google's Terms of Service**: This project is not intended to bypass rate limits, circumvent account restrictions, or violate Google's Terms of Service. You are solely responsible for ensuring your use complies with Google's Terms of Service and applicable subscription agreements.

## What It Does

- **Fill-first account pool routing with session affinity**: Routes new conversations to the highest-priority eligible account in your pool, keeps active multi-turn sessions pinned to their serving account to preserve server-side prompt caches across `promote` or cooldown recovery, and fails over cleanly when a quota group (`gemini`, `argon`, `3p`) enters cooldown.
- **Multi-tier visibility**: Tracks per-account subscription tiers (`ULTRA`, `PRO`, `FREE`), advertised model catalogs, live quota buckets, weekly API-equivalent USD / token breakdowns, and per-model generation throughput / TTFT statistics (`agy-proxy accounts`, `agy-proxy usage`, `agy-proxy stats`).
- **Context-loss protection**: Detects truncated prompt contexts and silent session resets before relaying streams, with peer corroboration so stale watermarks do not disable healthy accounts.
- **Graceful reload & health probes**: Supports zero-drop restarts (`agy-proxy restart`), per-account long-context health checks (`agy-proxy test`), and optional 5-hour / weekly quota window warmups (`agy-proxy auto-refresh`).

## Quick Start

Install from source:

```bash
cargo install --path . --locked
```

Add one or more accounts to the local pool:

```bash
agy-proxy login
```

Start the local loopback listener:

```bash
agy-proxy serve --listen 127.0.0.1:18787
```

Point the official `agy` CLI at the local listener:

```bash
CLOUD_CODE_URL=http://127.0.0.1:18787 agy
```

Inspect pool health, quotas, weekly usage, and model TPS:

```bash
agy-proxy accounts
agy-proxy usage
agy-proxy stats
```

## License

Licensed under either of

- [Apache License, Version 2.0](LICENSE-APACHE)
- [MIT License](LICENSE-MIT)

at your option.

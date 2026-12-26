# Gemini API Auto-Switcher Gateway

A lightweight, self-hostable **multi-account Gemini API proxy and monitoring dashboard** built with FastAPI. Pool multiple Google Gemini API keys behind one unified endpoint with automatic `429`/`503` failover, dual OpenAI & Gemini Native protocol support, encrypted key storage, and zero-cost serverless hosting on **Vercel + Neon Postgres** (or Docker/SQLite).

## Live Portfolio Playground

Try the full dashboard and API endpoints in your browser — **no login and no real API keys required**:

- **Live Demo:** https://gemini-gateway-playground.vercel.app
- Includes **3 pre-seeded simulated keys**, live Chart.js traffic monitor, routing strategies (`round_robin`, `least_used`, `fill_first`), and one-click buttons for **Simulate 200 OK**, **Simulate 429 Auto-Failover**, **Burst ×5**, and **Reset Sandbox**.
- Powered by `DEMO_MODE=true` (isolated sandbox with mocked upstream responses; never touches real keys or a production database).

## Key Features

- **Dual-Protocol API**
  - OpenAI-compatible endpoints: `GET /v1/models`, `POST /v1/chat/completions` (including SSE streaming and multimodal image input), and `POST /v1/audio/speech` (TTS via Gemini native audio models, returning `audio/wav` or `audio/pcm`)
  - Gemini Native endpoints: `GET /v1beta/models`, `POST /v1beta/models/{model}:generateContent` and `:streamGenerateContent`
- **Smart Multi-Key Routing & Failover**
  - Strategies: `round_robin`, `least_used`, and `fill_first`
  - **Model-specific cooldowns:** `429`/`503` puts only the `(key_id, model_id)` pair on cooldown without blocking other models on the same key
  - **Error classification:** `400` bad requests return immediately without rotating keys; `401`/`403` automatically quarantine invalid keys and fail over
  - Shared cooldown synchronization across serverless instances when running on PostgreSQL
- **Security & Key Management**
  - API keys encrypted at rest with **Fernet** (`FERNET_SECRET_KEY` env var on Postgres, or local `data/.secret.key` on SQLite)
  - Isolated virtual project keys (`sk-gw-...`) per app or workflow for access control and per-project usage tracking
  - Live key verification and duplicate detection before saving
  - Passphrase-encrypted JSON backup export & restore
- **Monitoring Dashboard & Quotas**
  - Real-time KPIs, rolling traffic chart, per-key health/cooldowns, model catalog sync from Google `/v1beta/models`, and recent failover traces
  - Automatic daily **Pacific Time (`America/Los_Angeles`)** RPD counter reset using `tzdata` + `zoneinfo`

---

## Deployment Options

### 1. Zero-Cost Serverless: Vercel Hobby + Neon Postgres

`vercel.json` is preconfigured for Python FastAPI on **Fluid Compute** (`300s` max duration, `sin1` region).

1. Fork or import this repository into **Vercel** (Hobby plan — \$0/mo).
2. Add **Neon Postgres** (Free tier) from the Vercel project's **Storage** tab so `DATABASE_URL` and `POSTGRES_URL` are automatically injected.
3. Generate a Fernet encryption key:
   ```bash
   python3 -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
   ```
4. Set environment variables in Vercel Project Settings (**Sensitive**):
   - `FERNET_SECRET_KEY` — the key generated above
   - `ADMIN_PASSWORD` — a strong password for the admin dashboard
5. Deploy! The schema and default models/settings initialize automatically on first request (serialized with `pg_advisory_xact_lock` for safe concurrent cold starts).

### 2. Docker Compose (Local or VPS)

Runs with persistent local SQLite stored in `./data:/app/data`:

```bash
export ADMIN_PASSWORD="your-strong-password"
docker compose up -d --build
```

The container listens on `${PORT:-8000}` and includes `--proxy-headers` for HTTPS reverse proxies such as Caddy or Nginx.

### 3. Local Python

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export ADMIN_PASSWORD="your-strong-password"
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open `http://localhost:8000` to access the dashboard.

---

## Quick API Usage

Create a virtual key (`sk-gw-...`) in the dashboard, then point your client at the gateway.

### OpenAI-Compatible (`/v1/chat/completions`)

```bash
curl https://your-gateway-url/v1/chat/completions \
  -H "Authorization: Bearer sk-gw-your-virtual-key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemini-2.5-flash",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": false
  }'
```

### Gemini Native (`/v1beta/models/...:generateContent`)

```bash
curl "https://your-gateway-url/v1beta/models/gemini-2.5-flash:generateContent" \
  -H "x-goog-api-key: sk-gw-your-virtual-key" \
  -H "Content-Type: application/json" \
  -d '{
    "contents": [{"parts": [{"text": "Hello!"}]}]
  }'
```

### Health Check

```bash
curl https://your-gateway-url/health
```

---

## Environment Variables

See [`.env.example`](.env.example) for the complete list:

| Variable | Required | Description |
| :--- | :--- | :--- |
| `ADMIN_PASSWORD` | Recommended | Initial admin dashboard password (can be changed inside the UI) |
| `DATABASE_URL` | Serverless / Postgres | PostgreSQL connection URL (e.g., Neon). Omit to use local SQLite |
| `FERNET_SECRET_KEY` | When using Postgres | Base64 Fernet key used to encrypt Gemini API keys at rest |
| `DATA_DIR` | Optional | Directory for SQLite `gateway.db` and `.secret.key` in local/Docker mode |
| `GEMINI_API_BASE_URL` | Optional | Override upstream Gemini API base URL |
| `DEMO_MODE` | Optional | Set to `true` to run an isolated Portfolio Playground sandbox with simulated upstream responses and no login wall |

---

## Security Notes

- Always set a strong `ADMIN_PASSWORD` in production and rotate it from the dashboard if needed.
- Never commit `.env*`, `data/`, `*.db*`, `.secret.key`, or `.vercel/` to version control (already excluded in `.gitignore`).
- Keep `FERNET_SECRET_KEY` backed up safely — losing it prevents decrypting keys stored in PostgreSQL.
- When migrating between instances, use the dashboard's **passphrase-encrypted backup export & import**.

## License

This project is licensed under the [MIT License](LICENSE).

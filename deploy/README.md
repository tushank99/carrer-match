# Deploying CareerMatch (free)

Everything runs on one free VM: Caddy (HTTPS + UI) → FastAPI → Postgres (ParadeDB + pgvector) / Redis, plus the
ingest/embedding worker. Only ports 80/443 are exposed.

**Server:** Oracle Cloud Always Free, Ampere A1 (ARM64), 4 OCPU / 24 GB RAM, Ubuntu 24.04. Free forever.
(Any x86 VM works too: set the repo variable `PLATFORM=linux/amd64`.)

**Domain:** free DuckDNS subdomain (e.g. `careermatch.duckdns.org`) pointing at the VM's public IP.
Caddy gets the Let's Encrypt certificate automatically on first start.

## 1. One-time VM setup
```bash
sudo apt update && sudo apt install -y docker.io docker-compose-v2
sudo usermod -aG docker $USER && newgrp docker

# Oracle images block ports at the OS level too (in addition to the VCN security list)
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
sudo netfilter-persistent save

mkdir -p ~/careermatch && cd ~/careermatch
cat > .env <<EOF
POSTGRES_PASSWORD=$(openssl rand -hex 24)
DOMAIN=careermatch.duckdns.org
GROQ_API_KEY=...
GEMINI_API_KEY=...
LLM_DAILY_REQUEST_LIMIT=500
EOF
chmod 600 .env
```
In the Oracle console, add ingress rules for TCP 80 and 443 to the VCN security list.

## 2. GitHub secrets (repo → Settings → Secrets and variables → Actions)
| Secret | Value |
|---|---|
| `DEPLOY_HOST` | VM public IP (or the DuckDNS domain) |
| `DEPLOY_USER` | `ubuntu` (Oracle Ubuntu images) |
| `DEPLOY_SSH_KEY` | private key whose public half is in the VM's `~/.ssh/authorized_keys` |
| `GROQ_API_KEY`, `GEMINI_API_KEY` | optional, enables the LLM-judge gate in CI |

## 3. Deploy
Actions → **deploy** → Run workflow. It builds the ARM64 image natively, pushes it to GHCR, builds the UI,
copies `deploy/`, `data/` (board lists, trained ranker) and the UI build to the VM, logs the VM in to GHCR
(works for private packages) and restarts the stack. Migrations run automatically when the API starts.

## 4. First data load (once, on the VM)
```bash
cd ~/careermatch
C="docker compose --env-file .env -f deploy/docker-compose.prod.yml"
$C exec api python -m app.cli ingest     # ~84 boards, ~13K postings
$C exec api python -m app.cli embed      # one-off bulk embedding; afterwards only changed postings
```
After that the worker re-ingests every 6 hours and embeds changes every 2 minutes.
Check: `https://<your-domain>/v1/stats`.

## Protection built in
- Per-IP rate limits (Redis): sign-up 5/h, explanations 30/h, agent 20/h, recommendations 30/min, search 60/min.
- Global daily cap on LLM-backed requests (`LLM_DAILY_REQUEST_LIMIT`), so the free Groq/Gemini quota can't be drained;
  search keeps working when it's hit.
- Per-user access token issued at sign-up; required for every user-scoped endpoint.
- CORS limited to `https://$DOMAIN`; Postgres/Redis not exposed; security headers and a 6 MB body limit in Caddy.

## Useful commands
```bash
$C logs -f api worker          # logs
$C ps                          # status
$C exec db psql -U careermatch # SQL shell
```

# Deploying CareerMatch (free)

**Server:** Oracle Cloud Always Free (Ampere A1, 4 OCPU / 24 GB RAM, free forever), or AWS EC2 `t4g.medium`
on new-account credits. Ubuntu 24.04, ARM64. 24 GB on Oracle also makes the bulk embedding fast enough.

**Domain:** a free DuckDNS subdomain (e.g. `careermatch.duckdns.org`) pointed at the VM's IP. Caddy gets HTTPS
automatically.

## One-time server setup
```bash
sudo apt update && sudo apt install -y docker.io docker-compose-v2 && sudo usermod -aG docker $USER
mkdir -p ~/careermatch && cd ~/careermatch
cat > .env <<EOF
POSTGRES_PASSWORD=<long random string>
DOMAIN=careermatch.duckdns.org
GROQ_API_KEY=...
GEMINI_API_KEY=...
EOF
```
Open ports 80 and 443 in the cloud firewall (Oracle: VCN security list **and** `sudo iptables`).

## Deploy
GitHub → Actions → **deploy** → Run workflow (needs repo secrets `DEPLOY_HOST`, `DEPLOY_USER`, `DEPLOY_SSH_KEY`).

First run on the server:
```bash
docker compose --env-file .env -f deploy/docker-compose.prod.yml exec api python -m app.cli ingest
docker compose --env-file .env -f deploy/docker-compose.prod.yml exec api python -m app.cli embed
```
After that the worker re-ingests every 6 hours and embeds changed postings every 2 minutes.

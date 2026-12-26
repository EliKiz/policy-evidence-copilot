#!/bin/bash
# Start Langfuse and Policy Evidence Copilot on this Mac and connect them.
# Run it again at any time: it keeps the data, the keys and your login.
set -euo pipefail

root="$(cd "$(dirname "$0")" && pwd)"
project="$root/policy-evidence-copilot"
langfuse="$root/langfuse"
settings="$project/.env"

say() { printf '\n== %s\n' "$*"; }
stop() { printf '\n!! %s\n' "$*" >&2; exit 1; }

[ -f "$project/compose.yaml" ] || stop "No project in $project"
command -v docker >/dev/null || stop "Docker is not installed or was never started. Open Docker once, then run this again."

if ! docker info >/dev/null 2>&1; then
  say "Starting Docker"
  open -a Docker || stop "Open Docker yourself, then run this again."
  for _ in $(seq 60); do docker info >/dev/null 2>&1 && break; sleep 3; done
  docker info >/dev/null 2>&1 || stop "Docker did not start. Look at its window, then run this again."
fi

[ -d "$langfuse" ] || git clone --quiet --depth 1 https://github.com/langfuse/langfuse.git "$langfuse"

if ! grep -q '^LANGFUSE_PUBLIC_KEY=.' "$settings" 2>/dev/null; then
  say "Choose a login for your local Langfuse. It stays on this Mac."
  read -r -p "Email (any, for example me@example.com): " email
  case "$email" in *?@?*.?*) ;; *) stop "That is not an email address." ;; esac
  read -r -s -p "New password, at least 8 characters, not one you use elsewhere: " password; echo
  [ "${#password}" -ge 8 ] || stop "The password is too short."
  public="pk-lf-$(openssl rand -hex 16)"
  secret="sk-lf-$(openssl rand -hex 16)"
  export LANGFUSE_INIT_ORG_ID=local LANGFUSE_INIT_ORG_NAME=Local
  export LANGFUSE_INIT_PROJECT_ID=policy-copilot LANGFUSE_INIT_PROJECT_NAME="Policy Evidence Copilot"
  export LANGFUSE_INIT_PROJECT_PUBLIC_KEY="$public" LANGFUSE_INIT_PROJECT_SECRET_KEY="$secret"
  export LANGFUSE_INIT_USER_EMAIL="$email" LANGFUSE_INIT_USER_NAME=Local LANGFUSE_INIT_USER_PASSWORD="$password"
fi

say "Starting Langfuse. The first start downloads several images."
export TELEMETRY_ENABLED=false
(cd "$langfuse" && docker compose up --detach)
for _ in $(seq 100); do curl -fsS http://127.0.0.1:3000/api/public/health >/dev/null 2>&1 && break; sleep 3; done
curl -fsS http://127.0.0.1:3000/api/public/health >/dev/null || stop "Langfuse did not answer on port 3000."

# Save the keys only after Langfuse accepted them, so a failed first start can be repeated.
if [ -n "${public:-}" ]; then
  curl -fsS -u "$public:$secret" http://127.0.0.1:3000/api/public/projects >/dev/null \
    || stop "Langfuse rejected the new keys. An older Langfuse may already hold data here."
  (umask 077; printf '%s\n' "LANGFUSE_BASE_URL=http://host.docker.internal:3000" \
    "LANGFUSE_PUBLIC_KEY=$public" "LANGFUSE_SECRET_KEY=$secret" >> "$settings")
fi

say "Starting the project. The first start downloads a 3 GB model."
(cd "$project" && docker compose up --build --wait --wait-timeout 1800)

say "Ready"
echo "Ask questions:  http://127.0.0.1:8000"
echo "See traces:     http://localhost:3000"
if [ "$(uname)" = Darwin ]; then open http://127.0.0.1:8000 http://localhost:3000; fi

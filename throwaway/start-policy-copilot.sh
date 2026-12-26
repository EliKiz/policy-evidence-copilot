#!/bin/bash
# Start Langfuse and Policy Evidence Copilot on this Mac and connect them.
# Run it again at any time: it keeps the data, the keys and your login.
set -euo pipefail

root="$(cd "$(dirname "$0")" && pwd)"
project="$root/policy-evidence-copilot"
langfuse="$root/langfuse"
settings="$project/.env"
address=http://host.docker.internal:3000

say() { printf '\n== %s\n' "$*"; }
stop() { printf '\n!! %s\n' "$*" >&2; exit 1; }
again="then run this again: bash $root/start-policy-copilot.sh"

# Exported values would override the .env file.
unset LANGFUSE_BASE_URL LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY

[ -f "$project/compose.yaml" ] || stop "No project in $project"
command -v docker >/dev/null || stop "The docker command is missing. Open Docker once, $again"

if ! docker info >/dev/null 2>&1; then
  say "Starting Docker"
  open -a Docker || stop "Open Docker yourself, $again"
  for _ in $(seq 60); do docker info >/dev/null 2>&1 && break; sleep 3; done
  docker info >/dev/null 2>&1 || stop "Docker did not start. Look at its window, $again"
fi

[ -d "$langfuse/.git" ] || git clone --quiet --depth 1 https://github.com/langfuse/langfuse.git "$langfuse"

# Publish only what is needed, and only on this Mac: the file uses default passwords.
cat > "$langfuse/docker-compose.override.yml" <<'YAML'
services:
  langfuse-web: {ports: !override ["127.0.0.1:3000:3000"]}
  minio: {ports: !override ["127.0.0.1:9090:9000"]}
  langfuse-worker: {ports: !reset []}
  langfuse-ai-gateway: {ports: !reset []}
  clickhouse: {ports: !reset []}
  redis: {ports: !reset []}
  postgres: {ports: !reset []}
YAML

port_is_free() { # port, folder of the Compose project that may already hold it, service
  [ -n "$(cd "$2" && docker compose ps --quiet --status running "$3" 2>/dev/null)" ] && return
  local owner
  owner="$(lsof -nP -iTCP:"$1" -sTCP:LISTEN 2>/dev/null | awk 'NR==2 {print $1}' || true)"
  [ -z "$owner" ] || stop "Port $1 is used by $owner. Quit it, $again"
}
port_is_free 3000 "$langfuse" langfuse-web
port_is_free 9090 "$langfuse" minio
port_is_free 8000 "$project" api
port_is_free 8081 "$project" llm

value() { sed -n "s/^$1=//p" "$settings" 2>/dev/null | tail -n 1; }
public="$(value LANGFUSE_PUBLIC_KEY)"
secret="$(value LANGFUSE_SECRET_KEY)"
if [ -z "$public$secret$(value LANGFUSE_BASE_URL)" ]; then
  say "Choose a login for your local Langfuse. It stays on this Mac."
  echo "If you already chose one here, enter the same one."
  read -r -p "Email (any, for example me@example.com): " email
  case "$email" in *[[:space:]]*) stop "Enter the email without spaces." ;; *?@?*.?*) ;; *) stop "That is not an email address." ;; esac
  read -r -s -p "Password, at least 8 characters, not one you use elsewhere: " password; echo
  [ "${#password}" -ge 8 ] || stop "The password is too short."
  public="pk-lf-$(openssl rand -hex 16)"
  secret="sk-lf-$(openssl rand -hex 16)"
  new=1
  export LANGFUSE_INIT_ORG_ID=local LANGFUSE_INIT_ORG_NAME=Local
  export LANGFUSE_INIT_PROJECT_ID=policy-copilot LANGFUSE_INIT_PROJECT_NAME="Policy Evidence Copilot"
  export LANGFUSE_INIT_PROJECT_PUBLIC_KEY="$public" LANGFUSE_INIT_PROJECT_SECRET_KEY="$secret"
  export LANGFUSE_INIT_USER_EMAIL="$email" LANGFUSE_INIT_USER_NAME=Local LANGFUSE_INIT_USER_PASSWORD="$password"
elif [ -z "$public" ] || [ -z "$secret" ] || [ "$(value LANGFUSE_BASE_URL)" != "$address" ]; then
  stop "$settings has other LANGFUSE_ lines. Remove them, $again"
fi

say "Starting Langfuse. The first start downloads several images."
export TELEMETRY_ENABLED=false
logs="cd $langfuse && docker compose logs langfuse-web"
(cd "$langfuse" && docker compose up --detach langfuse-web langfuse-worker) \
  || stop "Docker could not start Langfuse, the reason is above. Fix it, $again"
healthy() { curl -fsS --max-time 5 http://127.0.0.1:3000/api/public/health 2>/dev/null | grep -q '"version"'; }
for _ in $(seq 100); do healthy && break; sleep 3; done
healthy || stop "Langfuse is still not ready. Wait a minute, $again
If it repeats, look at: $logs"
# The keys go through standard input, so they do not show up in the process list.
printf 'user = "%s:%s"\n' "$public" "$secret" \
  | curl -fsS --max-time 10 -K - http://127.0.0.1:3000/api/public/projects 2>/dev/null | grep -q '"id"' \
  || stop "Langfuse did not accept the keys. Look at: $logs"

if [ -n "${new:-}" ]; then
  touch "$settings" && chmod 600 "$settings"
  [ -z "$(tail -c 1 "$settings")" ] || echo >> "$settings"
  printf '%s\n' "LANGFUSE_BASE_URL=$address" "LANGFUSE_PUBLIC_KEY=$public" "LANGFUSE_SECRET_KEY=$secret" >> "$settings"
fi

say "Starting the project. The first start downloads a 3 GB model."
(cd "$project" && docker compose up --build --wait --wait-timeout 1800) \
  || stop "The project did not start, the reason is above. If the model was still downloading, wait a few minutes, $again"

say "Ready"
echo "Ask questions:  http://127.0.0.1:8000"
echo "See traces:     http://localhost:3000"
if [ "$(uname)" = Darwin ]; then open http://127.0.0.1:8000 http://localhost:3000; fi

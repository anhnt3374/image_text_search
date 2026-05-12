#!/usr/bin/env bash
# Deploy simple_search_tib to a vast.ai instance.
#
# Usage:
#   ./deploy_vast.sh "ssh -p 12345 root@ssh4.vast.ai"
#   ./deploy_vast.sh "ssh -p 12345 root@ssh4.vast.ai" --skip-index
#   ./deploy_vast.sh "ssh -p 12345 root@ssh4.vast.ai" --index-limit 50
#
# Flags:
#   --skip-build      Don't rebuild docker images (use existing)
#   --skip-index      Don't run script/index.py (UI will be empty)
#   --index-limit N   Pass --limit N to index.py (smoke test)
#   --rebuild-index   Pass --rebuild to index.py (drop & recreate collection)
#
# Env overrides:
#   REMOTE_DIR        Default /workspace/simple_search_tib
#   HF_TOKEN          Forwarded to remote if set (for gated models / rate limits)

set -euo pipefail

# ---------- args ----------
if [[ $# -lt 1 ]]; then
    echo "Usage: $0 'ssh -p PORT user@host' [--skip-build] [--skip-index] [--index-limit N] [--rebuild-index]"
    exit 2
fi

SSH_CMD="$1"; shift
SKIP_BUILD=0
SKIP_INDEX=0
INDEX_LIMIT=""
REBUILD_INDEX=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-build)   SKIP_BUILD=1; shift ;;
        --skip-index)   SKIP_INDEX=1; shift ;;
        --index-limit)  INDEX_LIMIT="$2"; shift 2 ;;
        --rebuild-index) REBUILD_INDEX=1; shift ;;
        *) echo "Unknown flag: $1"; exit 2 ;;
    esac
done

SSH_PORT="$(echo "$SSH_CMD" | grep -oE -- '-p[[:space:]]+[0-9]+' | grep -oE '[0-9]+' || true)"
SSH_HOST="$(echo "$SSH_CMD" | awk '{print $NF}')"
if [[ -z "$SSH_PORT" || -z "$SSH_HOST" ]]; then
    echo "ERROR: could not parse port/host from '$SSH_CMD'"
    exit 2
fi

REMOTE_DIR="${REMOTE_DIR:-/workspace/simple_search_tib}"
LOCAL_DIR="$(cd "$(dirname "$0")" && pwd)"

# ---------- helpers ----------
say()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
ok()   { printf '\033[1;32m    OK\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m    WARN\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m    FAIL\033[0m %s\n' "$*"; exit 1; }

remote() { ssh -o StrictHostKeyChecking=accept-new -p "$SSH_PORT" "$SSH_HOST" "$@"; }
remote_sh() { remote "bash -lc '$*'"; }

# ---------- 1. preflight ----------
say "[1/9] Preflight on $SSH_HOST:$SSH_PORT"
remote "true" || die "SSH connection failed"
ok "SSH reachable"

remote "command -v nvidia-smi >/dev/null && nvidia-smi -L" \
    || die "nvidia-smi missing — pick a vast.ai template with CUDA"
ok "GPU visible"

remote "command -v docker >/dev/null && docker compose version >/dev/null" \
    || die "docker / docker compose missing on remote"
ok "Docker + Compose present"

remote "docker info 2>&1 | grep -q 'nvidia'" \
    || warn "nvidia docker runtime not detected — GPU containers may fail"

# ---------- 2. rsync code ----------
say "[2/9] Sync code → $REMOTE_DIR"
remote "mkdir -p $REMOTE_DIR"
rsync -az --delete \
    --exclude='.git/' \
    --exclude='.venv/' \
    --exclude='**/__pycache__/' \
    --exclude='**/.pytest_cache/' \
    --exclude='ui/db.sqlite3' \
    --exclude='notebook/' \
    --exclude='deploy_vast.sh' \
    -e "ssh -p $SSH_PORT" \
    "$LOCAL_DIR/" "$SSH_HOST:$REMOTE_DIR/"
ok "Source synced"

# ---------- 3. data files ----------
say "[3/9] Verify data files on remote"
for f in product.csv florence_metadata.jsonl; do
    remote "test -f $REMOTE_DIR/$f" || die "$f missing on remote after rsync"
done
ok "product.csv + florence_metadata.jsonl present"

# ---------- 4. HF token (optional) ----------
if [[ -n "${HF_TOKEN:-}" ]]; then
    say "[4/9] Forward HF_TOKEN"
    remote "echo 'HF_TOKEN=$HF_TOKEN' >> $REMOTE_DIR/.env"
    ok "HF_TOKEN written to remote .env"
else
    say "[4/9] No HF_TOKEN set (skip)"
    warn "If HF rate-limits the download, export HF_TOKEN locally and re-run"
fi

# ---------- 5. build images ----------
if [[ $SKIP_BUILD -eq 0 ]]; then
    say "[5/9] docker compose build (this can take 10-15 min the first time)"
    remote_sh "cd $REMOTE_DIR && docker compose build"
    ok "Images built"
else
    say "[5/9] --skip-build, reusing existing images"
fi

# ---------- 6. infra (etcd, minio, milvus) ----------
say "[6/9] Start infra: etcd + minio + milvus"
remote_sh "cd $REMOTE_DIR && docker compose up -d --wait etcd minio milvus"
ok "Milvus healthy"

# ---------- 7. GPU services ----------
# Skip qwen-vl when ENABLE_FINAL_RERANK is off (default) — saves ~5 min model
# download and ~6GB VRAM. UI is wired to fall back to no rerank in that mode.
GPU_SERVICES="fg-clip-2"
if grep -qE '^ENABLE_FINAL_RERANK=(true|1|yes)$' "$LOCAL_DIR/.env" 2>/dev/null; then
    GPU_SERVICES="fg-clip-2 qwen-vl"
    say "[7/9] Start GPU services: $GPU_SERVICES (model download up to 5 min)"
else
    say "[7/9] Start GPU services: $GPU_SERVICES (qwen-vl skipped; ENABLE_FINAL_RERANK!=true)"
fi
remote_sh "cd $REMOTE_DIR && docker compose up -d --wait $GPU_SERVICES"
remote_sh "cd $REMOTE_DIR && docker compose exec -T fg-clip-2 nvidia-smi --query-gpu=memory.used,memory.total --format=csv" || warn "could not read VRAM"
ok "GPU services up: $GPU_SERVICES"

# ---------- 8. index ----------
if [[ $SKIP_INDEX -eq 0 ]]; then
    say "[8/9] Build host venv for script/index.py and run indexing"
    INDEX_FLAGS=""
    [[ -n "$INDEX_LIMIT" ]] && INDEX_FLAGS="$INDEX_FLAGS --limit $INDEX_LIMIT"
    [[ $REBUILD_INDEX -eq 1 ]] && INDEX_FLAGS="$INDEX_FLAGS --rebuild"

    remote_sh "cd $REMOTE_DIR/script && \
        if [ ! -d .venv ]; then \
            python3 -m venv .venv && \
            .venv/bin/pip install --upgrade pip && \
            .venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128; \
        fi && \
        [ -f .env ] || cp .env.example .env && \
        .venv/bin/python index.py --csv ../product.csv $INDEX_FLAGS"
    ok "Indexing finished"
else
    say "[8/9] --skip-index, leaving Milvus empty"
fi

# ---------- 9. UI + smoke test ----------
say "[9/9] Start UI and smoke-test"
remote_sh "cd $REMOTE_DIR && docker compose up -d ui"
sleep 3
remote_sh "curl -fsS -o /dev/null -w 'UI HTTP %{http_code}\n' http://localhost:8080/" \
    || warn "UI did not respond on :8080 yet — check 'docker compose logs ui'"
remote_sh "curl -fsS http://localhost:8080/api/filters/ | head -c 200" \
    && echo && ok "API responding"

# ---------- summary ----------
cat <<EOF

================================================================
  Deploy complete on $SSH_HOST:$SSH_PORT
================================================================

Open the UI:
  1. Go to vast.ai dashboard → your instance.
  2. Click the "Open Ports" / IP-address panel.
  3. Find the public mapping for container port 8080.
     Usually shows as:   <public-ip>:<external-port>  or
                         https://<id>.proxy.vast.ai/

Useful remote commands (ssh in first):
  cd $REMOTE_DIR
  docker compose ps
  docker compose logs -f ui
  docker compose logs -f fg-clip-2
  docker compose logs -f qwen-vl
  docker compose down              # stop everything (keeps named volumes)
  docker compose down -v           # NUKE volumes (Milvus index gone)

Re-run indexing only:
  ./deploy_vast.sh "$SSH_CMD" --skip-build

Re-run from scratch (drop collection):
  ./deploy_vast.sh "$SSH_CMD" --skip-build --rebuild-index
EOF

#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNNER_DIR="${RUNNER_DIR:-$HOME/actions-runner-nba}"
REPO_SLUG="$(gh repo view --json nameWithOwner --jq .nameWithOwner)"

case "$(uname -m)" in
  arm64) RUNNER_ARCH=arm64 ;;
  *) RUNNER_ARCH=x64 ;;
esac

VERSION="$(gh api repos/actions/runner/releases/latest --jq .tag_name)"
VERSION="${VERSION#v}"
TARBALL="actions-runner-osx-${RUNNER_ARCH}-${VERSION}.tar.gz"

mkdir -p "$RUNNER_DIR"
cd "$RUNNER_DIR"

if [ ! -x ./config.sh ]; then
  curl -fsSL -o "$TARBALL" "https://github.com/actions/runner/releases/download/v${VERSION}/${TARBALL}"
  tar xzf "$TARBALL"
  rm "$TARBALL"
fi

TOKEN="$(gh api -X POST "repos/${REPO_SLUG}/actions/runners/registration-token" --jq .token)"

./config.sh \
  --unattended \
  --replace \
  --url "https://github.com/${REPO_SLUG}" \
  --token "$TOKEN" \
  --name "$(hostname -s)-nba-scraper" \
  --labels nba-scraper \
  --work _work

touch .env
grep -v '^NBA_LOCAL_REPO=' .env > .env.tmp || true
echo "NBA_LOCAL_REPO=${REPO_ROOT}" >> .env.tmp
mv .env.tmp .env

./svc.sh install
./svc.sh start
./svc.sh status

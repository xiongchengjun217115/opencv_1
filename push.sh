#!/bin/bash
set -e

cd "$(dirname "$0")"

git add .
if ! git diff --cached --quiet; then
    git commit -m "$(date '+%Y-%m-%d %H:%M:%S')"
fi
git pull --rebase --autostash origin main
git push origin main

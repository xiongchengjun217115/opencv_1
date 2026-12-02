#!/bin/bash
set -e

cd "$(dirname "$0")"

git pull --rebase --autostash origin main

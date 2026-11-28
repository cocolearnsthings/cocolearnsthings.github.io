#!/usr/bin/env bash
# Sets up a fresh clone: pulls the theme and sets the commit identity for this repo only.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

git submodule update --init --recursive
git config --local user.name "Steph Huang"
git config --local user.email "qinglinghuang0728@gmail.com"

echo "Commit identity: $(git config user.name) <$(git config user.email)>"

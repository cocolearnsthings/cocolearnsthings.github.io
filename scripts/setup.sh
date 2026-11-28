#!/usr/bin/env bash
# Sets up a fresh clone: installs Hugo, pulls the theme and sets the commit identity for this repo only.
# Safe to run more than once. Needs Homebrew (https://brew.sh) when Hugo is missing.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

if ! command -v hugo >/dev/null; then
    command -v brew >/dev/null || {
        echo "Error: hugo is not installed and Homebrew is missing. Install Homebrew from https://brew.sh, then run this script again." >&2
        exit 1
    }
    brew install hugo
fi

git submodule update --init --recursive

git config --local user.name "Steph Huang"
git config --local user.email "qinglinghuang0728@gmail.com"

echo "Commit identity: $(git config user.name) <$(git config user.email)>"

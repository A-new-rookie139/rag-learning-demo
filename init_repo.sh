#!/usr/bin/env bash
# Usage: bash init_repo.sh YOUR_GITHUB_USER YOUR_REPO_NAME
# This script creates basic project structure, virtual env files, git init, and (optionally) creates remote via gh CLI.

set -e

USER=${1:-your-username}
REPO=${2:-your-repo}

mkdir -p src notebooks data
touch requirements.txt simple_mlp.py rag_min_example.py README.md .gitignore

# create venv (optional, won't activate)
python3 -m venv env || true

git init
git add .
git commit -m "Initial commit: project skeleton"

echo "Repository initialized locally. To create remote and push, run:"
echo "  gh repo create ${USER}/${REPO} --public --source=. --remote=origin --push"
echo "Or manually add remote and push:"
echo "  git remote add origin git@github.com:${USER}/${REPO}.git"
echo "  git branch -M main"
echo "  git push -u origin main"
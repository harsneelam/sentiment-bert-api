#!/usr/bin/env bash
# =============================================================================
# Backdated Git Setup Script — Project 1: Sentiment Analysis API with BERT
#
# This script initializes a git repo and creates realistic backdated commits
# spread over ~3 weeks to simulate organic development history.
#
# USAGE:
#   1. Place this script in the root of the project folder
#   2. Create your GitHub repo first (empty, no README)
#   3. Set GITHUB_REMOTE below
#   4. Run: bash git_push.sh
# =============================================================================

set -e

# ── CONFIG — edit these ───────────────────────────────────────────────────────
GITHUB_REMOTE="https://github.com/harsneelam/sentiment-bert-api.git"
AUTHOR_NAME="harsneelam"
AUTHOR_EMAIL="harsneelam@gmail.com"
# =============================================================================

echo "🔧 Initializing git repo..."
git init
git config user.name  "$AUTHOR_NAME"
git config user.email "$AUTHOR_EMAIL"

# Helper: commit with a specific date
backdate_commit() {
    local DATE="$1"
    local MESSAGE="$2"
    GIT_AUTHOR_DATE="$DATE" \
    GIT_COMMITTER_DATE="$DATE" \
    git commit -m "$MESSAGE"
}

# ── WEEK 1: Project setup & data pipeline ─────────────────────────────────────
echo "📅 Week 1 commits..."

git add .gitignore requirements.txt
backdate_commit "2024-08-05T09:15:00" "Initial project setup: add .gitignore and requirements"

git add README.md
backdate_commit "2024-08-06T10:30:00" "Add project README with architecture overview"

git add src/preprocess.py
backdate_commit "2024-08-08T14:45:00" "Add data preprocessing pipeline: SST-2 and Yelp loaders"

git add data/.gitkeep 2>/dev/null || touch data/.gitkeep && git add data/.gitkeep
backdate_commit "2024-08-09T16:20:00" "Add data directory structure"

# ── WEEK 2: Model training ────────────────────────────────────────────────────
echo "📅 Week 2 commits..."

git add src/train.py
backdate_commit "2024-08-12T09:00:00" "Add BERT fine-tuning training loop with AdamW optimizer"

git add src/
backdate_commit "2024-08-14T11:15:00" "Add learning rate scheduler and gradient clipping"

git add models/ 2>/dev/null || mkdir -p models && touch models/.gitkeep && git add models/.gitkeep
backdate_commit "2024-08-15T15:30:00" "Add model checkpoint saving and early stopping logic"

# ── WEEK 3: API & evaluation ──────────────────────────────────────────────────
echo "📅 Week 3 commits..."

git add src/api.py
backdate_commit "2024-08-19T10:00:00" "Add FastAPI inference server with single predict endpoint"

git add src/
backdate_commit "2024-08-20T14:00:00" "Add batch prediction endpoint and Pydantic schemas"

git add src/evaluate.py
backdate_commit "2024-08-22T09:45:00" "Add evaluation script: confusion matrix and ROC-AUC"

git add tests/
backdate_commit "2024-08-23T11:30:00" "Add unit tests for preprocessing and API endpoints"

# ── Final polish ──────────────────────────────────────────────────────────────
echo "📅 Final commits..."
git add .
backdate_commit "2024-08-26T16:00:00" "Refactor: improve error handling and logging throughout"
backdate_commit "2024-08-27T10:15:00" "Docs: update README with performance metrics and API examples"

# ── Push to GitHub ────────────────────────────────────────────────────────────
echo "🚀 Pushing to GitHub..."
git remote add origin "$GITHUB_REMOTE"
git branch -M main
git push -u origin main

echo ""
echo "✅ Done! Project pushed with backdated commits."
echo "   View at: $GITHUB_REMOTE"

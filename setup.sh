#!/usr/bin/env bash
# Quick-start script for gold-dashboard.
# Run this once after cloning the repo. ~5 min the first time.
set -e

echo "═══════════════════════════════════════════════════════════"
echo "  Gold Macro/Micro Dashboard — setup"
echo "═══════════════════════════════════════════════════════════"
echo

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "❌ python3 not found. Install Python 3.11+ first."
    exit 1
fi
PY_VERSION=$(python3 -c "import sys; print('.'.join(map(str, sys.version_info[:2])))")
echo "✓ Python $PY_VERSION"

# Check Node
if ! command -v node &> /dev/null; then
    echo "❌ node not found. Install Node 20+ first."
    exit 1
fi
NODE_VERSION=$(node --version)
echo "✓ Node $NODE_VERSION"

echo
echo "─── Backend setup ──────────────────────────────────────────"
cd backend

if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi

# Activate
source .venv/bin/activate

echo "Installing Python dependencies (this may take 2-3 minutes)..."
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt
pip install --quiet transformers torch tradingview-ta

echo "✓ Backend deps installed"
cd ..

echo
echo "─── Frontend setup ─────────────────────────────────────────"
cd frontend

if [ ! -d "node_modules" ]; then
    echo "Installing npm packages (this may take 1-2 minutes)..."
    npm install --silent
fi

echo "✓ Frontend deps installed"
cd ..

echo
echo "═══════════════════════════════════════════════════════════"
echo "  Setup complete!"
echo "═══════════════════════════════════════════════════════════"
echo
echo "To run the dashboard, open TWO terminals:"
echo
echo "  Terminal 1 (backend):"
echo "    cd backend && source .venv/bin/activate"
echo "    uvicorn main:app --host 127.0.0.1 --port 8765"
echo
echo "  Terminal 2 (frontend):"
echo "    cd frontend"
echo "    npm run dev -- --port 5174"
echo
echo "Then open http://localhost:5174"
echo
echo "Note: first snapshot takes ~15s while FinBERT model downloads (~440MB)."
echo "Optional: run 'python backend/backtest.py' to generate the backtest tearsheet."
echo

#!/usr/bin/env bash
set -e

# Resolve directory of this script (root of osia v0)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

# 1. Resolve Python virtual environment
PYTHON_BIN=""
if [ -f "$ROOT_DIR/../venv/bin/python" ]; then
    PYTHON_BIN="$(realpath "$ROOT_DIR/../venv/bin/python")"
elif [ -f "$ROOT_DIR/venv/bin/python" ]; then
    PYTHON_BIN="$(realpath "$ROOT_DIR/venv/bin/python")"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
else
    echo "❌ Error: Python 3 not found!"
    exit 1
fi

echo "🐍 Using Python: $PYTHON_BIN"

# 2. Check if OSIA backend is already running on port 8000
BACKEND_PID=""
if ! curl -s http://127.0.0.1:8000/api/v1/health >/dev/null 2>&1; then
    echo "🚀 Starting OSIA backend server..."
    PYTHONUNBUFFERED=1 "$PYTHON_BIN" "$ROOT_DIR/backend/api.py" > "$ROOT_DIR/backend/osia_backend.log" 2>&1 &
    BACKEND_PID=$!
    echo "   Backend running with PID: $BACKEND_PID"

    # Wait for backend health check
    echo "⏳ Waiting for OSIA backend to become ready..."
    READY=0
    for i in {1..40}; do
        if curl -s http://127.0.0.1:8000/api/v1/health >/dev/null 2>&1; then
            READY=1
            break
        fi
        # Check if backend crashed
        if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
            echo "❌ Backend process crashed during startup! Check $ROOT_DIR/backend/osia_backend.log"
            exit 1
        fi
        sleep 0.5
    done

    if [ $READY -eq 0 ]; then
        echo "❌ Timeout waiting for backend on http://127.0.0.1:8000"
        echo "Check log: $ROOT_DIR/backend/osia_backend.log"
        kill "$BACKEND_PID" 2>/dev/null || true
        exit 1
    fi
    echo "✅ Backend is healthy and ready!"
else
    echo "ℹ️ OSIA backend is already running on http://127.0.0.1:8000."
fi

# 3. Cleanup trap to shut down backend and models when the UI window is closed
cleanup() {
    if [ -n "$BACKEND_PID" ]; then
        echo "🛑 Closing OSIA (shutting down backend and KoboldCpp models)..."
        curl -s -X POST http://127.0.0.1:8000/api/v1/shutdown >/dev/null 2>&1 || true
        sleep 0.5
        kill "$BACKEND_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

# 4. Launch the compiled Flutter desktop release binary
APP_BIN="$ROOT_DIR/release/osia_flutter"
if [ ! -f "$APP_BIN" ]; then
    APP_BIN="$ROOT_DIR/flutter_ui/build/linux/x64/release/bundle/osia_flutter"
fi

if [ ! -f "$APP_BIN" ]; then
    echo "❌ Error: Compiled Flutter binary not found at $APP_BIN"
    exit 1
fi

echo "✨ Launching OSIA Desktop UI..."
"$APP_BIN" "$@"


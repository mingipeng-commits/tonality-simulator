#!/bin/bash
# Tonality Simulator — 彭明義風格模擬器
# Start the local web server

echo "========================================"
echo "  彭明義風格模擬器 Tonality Simulator"
echo "========================================"
echo ""

# Check if required files exist
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PARENT_DIR="$(dirname "$SCRIPT_DIR")"

# Look for vectordb.pkl in multiple locations
VECTORDB=""
for dir in "$SCRIPT_DIR" "$PARENT_DIR" "$SCRIPT_DIR/.."; do
    if [ -f "$dir/vectordb.pkl" ]; then
        VECTORDB="$dir/vectordb.pkl"
        break
    fi
done

if [ -z "$VECTORDB" ]; then
    echo "ERROR: vectordb.pkl not found. Please run build_vectordb.py first."
    echo "  python3 build_vectordb.py"
    exit 1
fi

echo "Vector DB: $VECTORDB"
echo ""
echo "Starting server at http://localhost:8000"
echo "Press Ctrl+C to stop"
echo ""

cd "$SCRIPT_DIR"
python3 -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload

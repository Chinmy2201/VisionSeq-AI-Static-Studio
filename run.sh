#!/bin/bash
# VisionSeq AI - Startup Launcher Script

cd "$(dirname "$0")"

echo "========================================================================="
echo "   VisionSeq AI - Real-World CNN & RNN Dual-Domain Studio"
echo "========================================================================="

PYTHON="/home/hemanth/jupyterenv/bin/python"

# Verify weights exist, otherwise train them
if [ ! -f "data/cnn_weights.pth" ]; then
    echo "[*] Pre-trained weights not found. Training models now..."
    PYTHONPATH=. $PYTHON visionseq/train_models.py
fi

echo "[*] Launching VisionSeq AI Live Web Server on port 8090..."
PYTHONPATH=. $PYTHON -m uvicorn app:app --host 0.0.0.0 --port 8090

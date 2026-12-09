#!/usr/bin/env bash
set -euo pipefail
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
EDGE_PYTHON=/data_6/ph/alpamayo2-edge-env/.venv/bin/python
"$EDGE_PYTHON" scripts/run_continuous_inference.py \
--data-root /data_6/ph/data/physicalai \
--chunk 341 \
--model-id /data_6/ph/model/Alpamayo2-Edge \
--local-files-only \
--gpu 0 \
--output /data_6/ph/outputs/chunk-0341

#!/bin/sh
# Runs once at image build time, with internet: save the embedding model for offline use.
# Model name and folder must match EMBEDDING_MODEL_NAME / EMBEDDING_CACHE_DIR in ledger/constants.py
# (the code is copied into the image only after this script runs).
set -e
python - <<'PY'
from fastembed import TextEmbedding
model = TextEmbedding("BAAI/bge-base-en-v1.5", cache_dir="/opt/models")
print("embedding model ready:", len(next(iter(model.embed(["warm up"])))), "dimensions")
PY

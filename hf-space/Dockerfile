# Image for the Hugging Face Space.
#
# This is deliberately not the Render Dockerfile. There, the corpus and index
# were built inside the image, which took 1h51m and then died on a 512 MB
# instance. Here the index is already in the repository as LFS objects, so the
# build only installs dependencies and bakes the two models. Nothing is
# embedded at build time and nothing is downloaded at boot.
FROM python:3.12-slim

# Spaces run the container as uid 1000, so everything the process writes must
# be owned by that user: rag.config creates data/ and reports/ on import.
RUN useradd -m -u 1000 user

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/app/data/cache \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=2

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# CPU-only torch: the GPU wheel is several gigabytes and useless on this tier.
# Retried because PyPI's file CDN returns intermittent 502s, and a failed wheel
# download is a bad way to lose a build.
RUN set -eu; \
    for spec in "torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu" \
                "-r requirements.txt"; do \
      n=0; \
      until pip install --no-cache-dir --retries 10 --timeout 60 $spec; do \
        n=$((n + 1)); \
        if [ "$n" -ge 4 ]; then \
          echo "pip install failed after $n attempts: $spec" >&2; \
          exit 1; \
        fi; \
        echo "pip install failed (attempt $n), retrying in $((n * 15))s: $spec" >&2; \
        sleep $((n * 15)); \
      done; \
    done

COPY rag ./rag
COPY scripts ./scripts
COPY benchmark.py ./
# The API mounts this at / when it exists, which puts the UI and the API on one
# origin. A Space has a single URL, so that is the only arrangement that works.
COPY web/dist ./web/dist

# Must match the index that is copied in below: a server that thinks there are
# four languages would answer from vectors it never loaded.
ENV RAG_LANGUAGES=eng_Latn,hin_Deva,ben_Beng,tam_Taml,tel_Telu,mar_Deva,guj_Gujr,kan_Knda,mal_Mlym,pan_Guru,ori_Orya
# The committed index was built at the full 1,200 query ids.
ENV RAG_N_QUERY_IDS=1200

# Both models are baked in. The cross-encoder is loaded lazily at runtime, so
# without this the first gated question would pay a 919 MB download rather than
# the 5.9 s load it is measured at.
RUN python -c "\
from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('intfloat/multilingual-e5-small'); \
CrossEncoder('cross-encoder/mmarco-mMiniLMv2-L12-H384-v1')"

# 2.0 GB of index, and the query list the UI samples from. Copied last so that
# editing code does not invalidate the layer holding them.
COPY data/index ./data/index
COPY data/corpus/queries.parquet ./data/corpus/queries.parquet

RUN chown -R user:user /app
USER user

# The encoder is in the image; going to the hub at boot would add a network
# round trip to every cold start.
ENV HF_HUB_OFFLINE=1

# Spaces route to 7860 by default.
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD curl -fsS http://127.0.0.1:7860/health || exit 1

CMD ["uvicorn", "rag.server:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]

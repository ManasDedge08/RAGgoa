---
title: Peoples
emoji: 🍺
colorFrom: blue
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: Multilingual RAG across eleven Indian languages, measured
---

# Peoples

A multilingual retrieval-augmented question answering demo over MSMARCO-XI,
covering eleven Indian languages with a full speech loop.

Source, benchmarks and the latency report live in the code repository:
<https://github.com/ManasDedge08/RAGgoa>

## What is in this Space

The index is committed here rather than built at image build time: 131,403
passages and 400,126 sentences, embedded with `intfloat/multilingual-e5-small`,
carried as LFS objects under `data/index/`. The build installs dependencies and
bakes the two models, then copies the index in.

## Configuration

`SARVAM_API_KEY` must be set as a Space secret for speech and synthesis. Without
it the API still answers, with the voice path stubbed.

The answer is served in two tiers, and they are reported separately on purpose.
Tier 1 is extractive and measured against a 200 ms budget. Tier 2 is LLM
synthesis and is never folded into that number.

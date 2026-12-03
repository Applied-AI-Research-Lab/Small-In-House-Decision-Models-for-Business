#!/bin/tcsh -f
foreach M (Cloudflare/clef Cloudflare/clef-flash perplexity-ai/pplx-decider-v1.1-27b Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-2B Qwen/Qwen3.5-4B google/gemma-4-E2B-it google/gemma-4-E4B-it answerdotai/ModernBERT-large)
  hf download $M
end

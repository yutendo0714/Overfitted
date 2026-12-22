"""Dynamic Dictionary (DD) entropy-model components for Cool-chic latents.

See docs/proposals/2026-12-22_dynamic_dictionary_proposal.txt (§5-§7) and
docs/phases/P01_dd-headroom.md.

* causal.py: which already-decoded symbols may serve as candidates (decoding-order causality),
  and how to gather / search them on a latent grid.
* mixture.py: Laplace-bin probabilities, the ARM + dictionary mixture, and rate in bits.
"""

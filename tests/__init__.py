"""Tests package.

Layout:
- ``tests/production`` — production/system tests
- ``tests/embeddings`` — embedding-program tests
- ``tests/embeddings/semantic_decision`` — prototype margin, encoder comparison,
  linear probe, and closeout
- ``tests/embeddings/candidate_generation`` — Evidence Retrieval, Semantic Linking,
  Semantic Deduplication
- ``tests/embeddings/hybrid`` — reserved for future Hybrid Semantic Verification tests
  (do not place Hybrid tests under candidate_generation)
- ``tests/helpers`` — shared helper libraries, not collected as tests
- ``tests/fixtures`` — fixture data
- ``tests/test_adversarial_lockbox.py`` — sealed lockbox (path frozen by SHA)
"""

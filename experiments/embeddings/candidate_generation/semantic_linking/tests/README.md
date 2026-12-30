Evidence Retrieval tests collected by repo-root pytest:

`python3 -m pytest tests/embeddings/candidate_generation/test_semantic_linking.py -q`

Do not place a nested `test_*.py` here; default pytest recursion would
double-collect it. Ordinary tests do not load or download models.

# Graph Identity Hybrid — experiment closeout

**Status:** `CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED`

**Decision:** `REJECT_GRAPH_IDENTITY_HYBRID`

**Final:** `SEALED_UNOPENED` (`final_opened=false`)

The independent final benchmark remained `SEALED_UNOPENED`. Final runtime
and gold were hash-checked only. They were not parsed, encoded, ranked,
scored, or semantically inspected.

Development execution completed correctly. The frozen development gate
failed on incremental-value clauses. Weak incremental results are a
scientific reject, not an execution failure, and not `INCONCLUSIVE`.

This does **not** claim that embeddings do not work, that embeddings
work, or that Qwen beats BM25.

Machine-readable closeout:
[`FINAL.json`](../../../../experiments/embeddings/hybrid/graph_identity_verified_retrieval/FINAL.json)

Development scoring record:
[`DEVELOPMENT.md`](DEVELOPMENT.md)

---

## Why the gate failed

On development, BM25 already retrieved every MATCH gold at rank 1 within
`inspection_k=3` for A and C. D therefore had no MATCH families where
gold became inspectable because of semantic candidate generation, and no
MATCH families with a strictly better gold outcome class than A.

`D_vs_A_incremental_value = 0` (need >= 3).
`D_vs_C_semantic_incremental_value = 0` (need >= 2).
Semantic-added useful rescues = 0 (need >= 3 across >= 2 HARD categories).

Safety, review burden, easy-MATCH, confusion, hard-conflict, and
structural-scope clauses passed.

No retuning. No threshold adjustment. No benchmark repair. No
implementation patch. No second development attempt. No opening final
“just to see.” No production integration.

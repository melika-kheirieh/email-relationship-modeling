# Evidence Retrieval v1 — representation-contract amendment

Objective correction, not performance-driven tuning.

## Reason

The first development run encoded **both** queries and retrieval documents with:

```
Instruct: <task>
Query:<text>
```

That is not the canonical Qwen3-Embedding retrieval contract.

Corrected:

- **Query:** `Instruct: <task>\nQuery:<query text>`
- **Document:** raw evidence/corpus text (no Instruct, no Query prefix)

`amendment_reason`: document side was encoded with query instruction; corrected
to canonical query-instructed / document-unprefixed Qwen retrieval contract.

## What was already observed

- Development results: yes (preserved as `development_pre_amendment.json`)
- Final rankings: **no**
- Benchmark, labels, splits, BM25, RRF, metrics, development gate, and final
  KEEP gate: **not changed**

## What stayed frozen

Model `Qwen/Qwen3-Embedding-0.6B` revision
`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`. Task instruction unchanged.
CPU, left padding, last-token pooling, L2, max 8192, reject_overlength,
`trust_remote_code=false`.

Dataset hashes unchanged from the original freeze.

Final remains `SEALED_UNOPENED`. Canonical closeout uses the post-amendment
development result. Pre-amendment artifacts remain historical provenance only.

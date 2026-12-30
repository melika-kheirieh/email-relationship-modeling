# Graph Identity Hybrid — adversarial implementation review

**Status:** `HYBRID_IMPLEMENTATION_PRE_FREEZE_REVIEW_PASSED`

Reviewed against frozen `protocol.json`
SHA-256 `857d9da20401336bb45a74c3524576275353e461c74d07ed197b3fb6af332443`.

Protocol and blueprint bytes were not changed in Checkpoint 2.

This review was performed on the implementation **before** implementation
freeze. Findings below were fixed before freeze unless marked as accepted
limitations.

## Challenge answers

1. **Can material agreement still accidentally produce ACCEPT?**
   No. ACCEPT requires ≥1 of E1–E4 plus entity overlap and no X-clause.
   Amount+deadline REVIEW is covered; it does not ACCEPT.

2. **Can one token span fire two E-anchors?**
   Event-id and typed instrument spans/norms are claimed before
   `stable_event_anchor`. Tests cover EVT and ticket tokens not becoming
   E3.

3. **Can UNKNOWN accidentally become agreement?**
   `Maybe.is_known` requires `Presence.KNOWN` and a non-None value.
   UNKNOWN vs UNKNOWN does not agree; UNKNOWN vs known does not
   contradict.

4. **Can ambiguous extraction silently choose one value?**
   `unique_or_unknown` / `unique_by_key` return AMBIGUOUS when several
   canonical values remain. AMBIGUOUS is not known.

5. **Can graph context features reorder unequal retrieval scores?**
   Sort key is `(-score, *ties)`. Tests assert unequal BM25 and cosine
   scores keep score order.

6. **Can semantic reserved slot consume >1 position?**
   `reserved_max` is frozen at 1; `reserved = qwen_only[:1]`. Extra
   Qwen-only ids are dropped.

7. **Can hybrid inspect >3 candidates?**
   `inspection_k` frozen at 3; runtime raises if the inspected list would
   exceed 3. Walk also slices to 3.

8. **Can Qwen-only candidate appear before BM25 fill?**
   Inspected list is `bm25_fill + reserved`. Tests assert Qwen-only is
   last.

9. **Can participant-only overlap satisfy ACCEPT scope?**
   Scope is `entity_ids` overlap only. Participant-only E1 does not
   ACCEPT.

10. **Can envelope series act as E4 without extracted instance?**
    E4 uses extracted series + instance only. Envelope series is REVIEW
    SERIES at most.

11. **Can same series + unknown instance ACCEPT?**
    That is `series_unresolved`. E4 cannot fire. ACCEPT only if E1–E3.

12. **Does series_unresolved incorrectly suppress E1–E3?**
    No. Tests cover unresolved series with E1, E2, and E3 still ACCEPT.

13. **Can a hard contradiction candidate become REVIEW?**
    `review_worthy` requires `not found_x`. Walk rejects and continues.

14. **Can an ACCEPT candidate be incorrectly returned as REVIEW?**
    `review_worthy` requires `not accepts`. Walk returns ACCEPT and stops.

15. **Does walk stop too early on REVIEW and miss later ACCEPT?**
    REVIEW records and continues. Test: review then ACCEPT → ACCEPT.

16. **Does walk fail to stop on ACCEPT?**
    First ACCEPT returns immediately. Later candidates are not inspected.

17. **Can same amount+deadline distinct event auto-accept?**
    No E-anchor → REVIEW or ABSTAIN, never ACCEPT.

18. **Can repeated event instances auto-accept?**
    Same extracted series + different instance → X3.

19. **Can validity mismatch be silently filtered during eligibility?**
    Validity is not an eligibility predicate. Superseded records remain
    eligible so X10 can inspect them.

20. **Can graph scope remove MATCH gold because of instance/validity/thread?**
    Those fields do not eligibility-exclude. Tests cover instance,
    validity, and thread mismatch remaining graph-eligible.

21. **Can gold/category/dangerous fields reach decision functions?**
    Runtime constructors and `**kwargs` reject them.

22. **Does semantic encoder import or test trigger model loading?**
    No transformers/torch import at module level. `encode_*` raises unless
    authorized. Checkpoint 2 tests never set the env flag.

23. **Can a hidden network/download path execute?**
    Unauthorized path never imports transformers. Authorized path uses
    `local_files_only=True` and refuses a missing snapshot rather than
    downloading. Checkpoint 2 does not authorize.

24. **Does any code depend on future benchmark content?**
    Fixtures use `impl-test-*` / `adv-test-*` only. No `gih-dev-*` /
    `gih-fin-*`. No JSONL authored.

25. **Did implementation subtly change inspection_k, pool policy, gates,
    encoder pin, or semantic_reserved_max?**
    Constants are frozen at 3 / 1 and the hybrid function rejects other
    values. Encoder pin and instruction hash match the protocol.

26. **Are any historical frozen artifacts modified?**
    Prior Hybrid protocol, FINAL.json, and sealed JSONL were hash-checked
    only. Not modified.

27. **Is any production file modified?**
    No `submission/src/`, `submission/output/`, Dockerfile, or
    `tools/run_full.sh` changes.

28. **Are deterministic outputs stable across repeated runs?**
    Ranking, hybrid policy, and walk are pure functions of envelopes and
    injected scores. Repeated unit tests are stable.

## Bugs found before freeze

1. Import-time `activate_src()` in the GIH test helper left this
   experiment's `src` on `sys.path` while Hybrid VSD tests collected
   `src.deterministic_ranker`.
2. Nesting GIH tests under `tests/embeddings/hybrid/` put both suites in
   the same Python package, so pytest re-imported VSD modules after GIH
   had replaced `src`.
3. `pytest_runtest_setup` re-activation reloaded `src` and broke VSD
   monkeypatches.
4. Late `from src import ...` inside GIH tests could bind Hybrid VSD
   `src` after that suite had been collected.
5. `bm25_consider_k` / `semantic_consider_k` could be passed as values
   other than 3.
6. An earlier `"rrf"` substring check matched a hybrid-policy docstring.

## Fixes made before freeze

- GIH tests moved to `tests/embeddings/graph_identity_verified_retrieval/`.
- Collection hookwrappers activate the matching `src` before each module
  import; GIH helper no longer auto-activates at import.
- Hybrid consider-k frozen at 3.
- Late src imports removed from GIH tests.
- Encoder remains lazy; AST tests forbid `transformers`/`torch` imports.

## Accepted limitations (not blockers)

- Quoted clauses inside `text` extract as current evidence (frozen input
  contract).
- Unequal stable anchors are not X-clauses; X1–X10 in `protocol.json`
  are exclusive.
- `superseded` vs `reversed` is not X10; X10 is current vs
  superseded/reversed.
- Qwen load exists behind an env gate for later authorized scoring and
  was not executed here.

## Status after review

`HYBRID_IMPLEMENTATION_PRE_FREEZE_REVIEW_PASSED`

No benchmark rows. No model execution. No development scoring.
No sealed final opened.

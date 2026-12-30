# Adversarial benchmark

## Purpose and evidence boundary

This benchmark protects semantic, provenance, identity, threading, scope, and
untrusted-content invariants that are easy to miss in ordinary happy-path
testing. Expectations come from the original tone rubric and task
specification (summarised in [`CONTRACTS.md`](CONTRACTS.md)) and the repository's identity/threading contracts. They were not generated from
`data/reference/` or treated as public Email Intelligence Pipeline labels.

The benchmark is independent of Email Intelligence Pipeline reference rows only in that limited
label-authoring sense. It exercises the same implementation and repository and
does not claim statistical independence or external representativeness.

## Development coverage

The development set reuses 23 existing logical regression cases rather than
duplicating them in a new framework. They remain in:

- `tests/production/test_tone.py`
- `tests/production/test_authored_region.py`
- `tests/production/test_identity_resolver.py`
- `tests/production/test_threading_audience.py`
- `tests/production/test_required_cases.py`
- `tests/production/test_contract_invariants.py`

## Identity and cross-layer attacks

The normal repository adversarial suite covers:

- shared role mailboxes with changing signers, plus a stable-signer control;
- isolation of quoted prior signatures from current-author identity evidence;
- same-display-name, similar-local-part, and similar-signer negatives across
  unrelated domains, alongside the stable same-domain signature-alias control;
- isolation of embedded `message/rfc822` sender, recipient, signature, and tone
  content from the current message;
- corrupt reply headers combined with subject collisions, alongside a valid
  reply-header control;
- cross-workspace canonical identity with workspace-scoped profile provenance;
- neutral authored replies isolated from hostile quoted content; and
- multi-message fixtures combining identity, MIME, threading, authored-region
  extraction, evidence selection, and tone.

No `REAL INVARIANT FAILURE` was found, so production identity logic did not
change. The sufficient hard-merge evidence remains two `PERSON` surfaces in
the same organisation and email domain, each with an independently stable
current-message signature resolving to the same normalised human name.
Display-name equality, similar local-parts, cross-domain signer similarity,
shared transport mailboxes, quoted signatures, forwarding, thread membership,
and tone were deliberately rejected as hard-merge evidence. Ambiguous
same-domain alias evidence remains `POSSIBLE_SAME_PARTY`; ambiguity is preserved
rather than promoted to canonical fact.

The selected coverage includes:

- substantive versus courtesy apology;
- FYI/status versus request, polite versus direct request, and escalation;
- explicit deadlines, short clocks, and no-rush/negated urgency;
- English, French, and Dutch semantic contrasts;
- calm authored replies above angry history, localized quote boundaries,
  signatures, disclaimers, and evidence-span provenance;
- stable signatures, changing/ambiguous role-mailbox signers, alias evidence,
  same names on different domains, and quoted signatures;
- corrupt reply headers, repeated-subject safeguards, participant continuity,
  and cross-workspace isolation;
- automated/short-content abstention and canonical workspace-scope invariants.

Subjective tone cases favor relative or metamorphic assertions. For example,
adding explicit no-rush language must not increase urgency. Exact assertions
are used for clear acts, abstention, MIME selection, identity, scope, and
threading contracts.

## Sealed lockbox

The lockbox contains 9 logical cases in `tests/test_adversarial_lockbox.py` and
2 full EML fixtures under `tests/fixtures/adversarial/lockbox/`. It adds held-out
coverage for:

- a French/Dutch multilingual request contrast and a simple code-switch;
- authored/quoted conflict with prompt injection in untrusted quoted history;
- ambiguous alias evidence and a role-mailbox/signature separation invariant;
- corrupt subject collision and cross-workspace reply-header isolation;
- divergent multipart plain/HTML source choice and encoded MIME text;
- authored-body instruction-like text tested against deterministic inference.

This is not an LLM prompt-injection security test. LLM prompt-injection
resistance was evaluated separately in the development-only LLM shadow
experiment; see `docs/EXPERIMENTS.md`.

The lockbox was constructed and sealed **after** the completed FR/NL hardening.
It is therefore a holdout only for subsequent feature work. It is not, and must
not be described as, a pre-hardening evaluation of that completed change.

Normal collection skips the entire module unless `EMAIL_PIPELINE_RUN_LOCKBOX=1` is set.
Do not probe its texts with production functions or inspect predictions before
the one final opening.

## Seal and opening policy

The deterministic seal is:

`tests/fixtures/adversarial/LOCKBOX_SHA256.txt`

It contains SHA-256 values for the test module and both lockbox fixtures, using
repository-relative paths and no timestamps or generated outputs.

Verify the seal immediately before final feature-freeze opening:

```sh
shasum -a 256 -c tests/fixtures/adversarial/LOCKBOX_SHA256.txt
```

Then open the lockbox exactly once:

```sh
EMAIL_PIPELINE_RUN_LOCKBOX=1 \
python3 -m pytest tests/test_adversarial_lockbox.py -v
```

Do not regenerate the seal after subsequent production feature work. If the
lockbox itself must be deliberately rebuilt before that work begins, hash the
test module and every lockbox fixture again in sorted relative-path order,
review the diff, and reseal before development resumes.

# External French/Dutch Diagnostic

The metrics and test counts in this document are historical snapshots from the
recorded hardening stages. The final pipeline metrics,
also historical, are in [`README.md`](../README.md#outputs-and-validation).

## Purpose and evidence boundary

This diagnostic asks whether the deterministic Email Intelligence Pipeline tone/act rules have broad
French or Dutch semantic blind spots relative to English. It does not treat an
external intent or tag as a Email Intelligence Pipeline label, and it did not use
`data/reference/` to choose cues, tests, thresholds, or changes.

The external sources are:

- Amazon MASSIVE (`AmazonScience/massive`, CC BY 4.0): parallel English,
  French, and Dutch localisations with shared IDs and intents. These are useful
  for language invariance, but many are voice-assistant commands rather than
  interpersonal email.
- EuroChef+ Customer Support (`BenTouss/eurochef-cs`, MIT): synthetic French
  and Dutch support messages with urgency/emotion tags. These tags support
  sampling and coarse diagnostics only; they are not ordinal tone truth.

The supplied bundle had SHA-256
`00c843272aee4f424d355a049f9945e6e508f3c358645a7d69f4e2c028e8f58c`.
Its Dataset Viewer paging was rate-limited, so the preparer was given a
temporary `/tmp`-only compatibility fix: paced `curl` requests plus a resumable
page cache. Sampling logic, seed, eligible rows, quotas, and output schemas were
unchanged. No external dataset was copied into the repository.

As of 2026-10-18 the Dataset Viewer no longer serves the script-based MASSIVE
dataset (HTTP 500 for `/splits`, HTTP 404 for `/rows`), so the MASSIVE part of
the current preparer cannot be replayed through it. The preparer records MASSIVE
as unavailable and still prepares EuroChef+; see
[`experiments/fr_nl_external/README.md`](../experiments/fr_nl_external/README.md).
The historical MASSIVE results below were not rerun and remain unchanged.

## Sample and method

The recorded diagnostic used a historical seed that is not published in this
release. The preparation script now defaults to `email-pipeline-fr-nl-v2`; new
samples under that seed are a separate diagnostic and must not be assigned the
historical metrics below.

| Diagnostic | Available | Used | Sampling |
|---|---:|---:|---|
| MASSIVE shared email-intent IDs | 271 | 16 parallel triples | Stable SHA-256 ranking, at least two per eligible intent before filling |
| EuroChef+ French/Dutch rows | 838 | 40 | 20 per language, stratified across urgent, low-priority, aggressive, frustrated, and fill buckets |

The 16 MASSIVE triples contain 2 `email_addcontact`, 6 `email_query`, 2
`email_querycontact`, and 6 `email_sendemail` cases. EuroChef+ contributes 20
French and 20 Dutch messages. The complete selected external rows and baseline
report were not retained in the repository; this document therefore records a
historical development diagnostic rather than an offline-replayable benchmark.
The French/Dutch results are development evidence with a retained protocol and
partial artifacts.

## Baseline observations

### REQUEST

MASSIVE REQUEST detection was 5/16 English, 0/16 French, and 3/16 Dutch.
The cross-language patterns were:

| Pattern | Count |
|---|---:|
| EN 0 / FR 0 / NL 0 | 11 |
| EN 1 / FR 0 / NL 0 | 2 |
| EN 1 / FR 0 / NL 1 | 3 |

All five inconsistent triples had an English REQUEST and a French miss. Manual
review found two especially transferable failures: a French explicit modal
request equivalent to “can you give me…”, and polite French/Dutch imperatives
equivalent to “please read…”. The other three are terse voice-assistant send or
reply commands. They demonstrate lexical asymmetry but are not, by themselves,
grounds for modelling application-navigation language as an email act.

EuroChef+ reinforced the transferable gap. Clear French requests expressed as
`svp`, an embedded conditional request, or a direct help/refund imperative were
missed when they lacked a question mark. Two clear Dutch forms also fell
through: an action-plus-“now” imperative and an embedded “I wonder whether”
request. This supports a semantic family of explicit modal, politeness, and
bounded imperative request constructions, not individual dataset phrases.

### Urgency

External-tag summaries were:

| Language | Tag | n | Mean predicted urgency | Histogram |
|---|---|---:|---:|---|
| French | urgent | 9 | 3.222 | 3: 8, 5: 1 |
| French | normal | 5 | 3.000 | 3: 5 |
| French | low_priority | 4 | 3.000 | 3: 4 |
| Dutch | urgent | 11 | 3.545 | 3: 8, 5: 3 |
| Dutch | normal | 3 | 3.667 | 3: 2, 5: 1 |
| Dutch | low_priority | 5 | 3.000 | 3: 5 |

The tags cannot be mapped to exact scores. Manual review nevertheless found at
least five French messages with explicit rubric-relevant pressure that remained
at 3: a next-day expiry, a one-hour clock, a fast/same-evening need, adjectival
“immediate”, and a next-morning dependency. A live-this-evening example was
also plausibly time-pressured but more context-dependent. In Dutch, a direct
action-“now” demand remained at 3; most other externally urgent cases had no
stated deadline and were correctly not promoted merely because the issue was
important or frustrating.

All sampled low-priority cases lacked explicit no-rush language. Their default
urgency of 3 is not evidence of a defect: an external workflow priority is not
the sender stating that there is no hurry.

### Warmth and complaint-like language

For external `aggressive` tags, French predictions were 4/4 at warmth 2. Dutch
predictions were 3/4 at warmth 1 and 1/4 at warmth 2. Manual review found that
three French cases contained recipient/service-directed blame, a cancellation
or bank threat, repeated contact, or an explicit scandal/unacceptability
judgement. These are rubric-valid cold/complaint signals. The fourth described
a broken site as a catastrophe without clearly criticising the recipient and
was rejected as generic negative sentiment.

Most externally `frustrated` messages simply described technical defects.
Those tags were not used to lower warmth. The Dutch aggressive case left at 2
was likewise a general exclamation about a stream failure rather than clear
recipient-directed criticism.

### Formality and deference

The sample did not reveal a comparably strong cross-language failure family.
No formality or deference expansion is proposed.

## Frozen family selection

The following production scope was selected before consulting any public
Email Intelligence Pipeline labels:

1. **REQUEST constructions** — explicit modal, politeness, embedded-request,
   and bounded imperative cues across English/French/Dutch. Strongest repeated
   evidence and direct multilingual leverage.
2. **Explicit near-term urgency** — same-day/next-day clocks, short durations,
   and morphological immediate variants, with no-rush precedence preserved.
   Strong French evidence and low semantic ambiguity when bounded.
3. **Recipient-directed complaint/repeated chase** — canonical explicit
   complaint evaluations and repeated-recipient-contact constructions, shared
   by warmth and communicative-act logic. This addresses the French/Dutch
   asymmetry without introducing generic sentiment scoring.

## Rejected false alarms and deliberate non-changes

- MASSIVE application-navigation, inbox-display, and bare contact-management
  commands are not assumed to be interpersonal email REQUEST gold.
- EuroChef+ `urgent` does not imply a Email Intelligence Pipeline score of 4 or 5; importance,
  frustration, billing impact, and elapsed time are not deadlines by themselves.
- EuroChef+ `low_priority` does not imply urgency 1 without authored no-rush
  wording.
- Generic negative sentiment and third-party criticism do not lower recipient
  warmth.
- No broad sentiment model, formality/deference expansion, apology change,
  identity/thread/scope change, training, external runtime dependency, or
  external phrase fixture was introduced.
- The external examples were not copied verbatim into tests or production
  rules; tests used independently constructed paraphrases and semantic
  contrasts.

## Frozen implementation outcome

The production change introduced shared semantic helpers for the three selected
families. Request decisions now reuse bounded modal, politeness, embedded, and
imperative surfaces. Urgency recognises equivalent near-term clocks across the
three languages while retaining no-rush precedence and coupling ambiguous Dutch
`nu` to an action imperative. Strong complaint/repeated-contact cues are shared
by warmth and acts, with an explicit third-party-context guard.

### External before/after

| Diagnostic | Baseline | Frozen change |
|---|---:|---:|
| MASSIVE REQUEST rate — EN | 0.3125 | 0.3125 |
| MASSIVE REQUEST rate — FR | 0.0000 | 0.1250 |
| MASSIVE REQUEST rate — NL | 0.1875 | 0.3125 |
| MASSIVE inconsistent triples | 5 | 3 |
| EuroChef+ REQUEST rate — FR | 0.4000 | 0.6000 |
| EuroChef+ REQUEST rate — NL | 0.6500 | 0.8500 |
| French external-urgent mean urgency | 3.222 | 4.333 |
| Dutch external-urgent mean urgency | 3.545 | 3.727 |
| French external-aggressive mean warmth | 2.000 | 1.500 |
| Dutch external-aggressive mean warmth | 1.250 | 1.250 |

The remaining three MASSIVE inconsistencies are terse voice-assistant send/reply
forms that were deliberately not turned into broad email rules. French normal
and low-priority urgency distributions remained unchanged, as did Dutch
low-priority cases. This is important negative evidence against tag chasing.

At case level, 14/40 EuroChef+ messages changed (10 French, 4 Dutch): 8 urgency
axis changes, 6 directness changes, 2 warmth changes, 8 REQUEST additions, one
COMPLAINT addition, and one ESCALATION addition. No act was removed. Four
localised MASSIVE rows changed, all by adding REQUEST. Manual review confirmed
that each change belongs to one of the frozen semantic families.

### Email Intelligence Pipeline semantic diff and release guard

Against the preserved baseline, 12/402 tone observations changed: seven gained
REQUEST and six increased urgency, with one observation in both sets. Six of 64
directional profiles changed downstream. Authored regions, canonical parties,
message participants, party assignments, possible-party pairs, relationship
edges, observation verdicts, evidence, and provenance were identical.

At that experiment stage, the public guard passed with 82 tests and validator
PASS. Identity metrics, coverage, over-claim, determinism, and all tone-axis
metrics were unchanged.
Acts macro-F1 moved from 0.9329 to 0.9362; REQUEST F1 moved from 0.9545 to
0.9778 while retaining precision 1.0. These public results were observed only
after the implementation was frozen and were not used to select or tune cues.

## Second conservative false-positive review

A subsequent manual review identified three precision risks: generic sentence-
initial `help` being read as an imperative, repeated third-party contact being
read as recipient escalation, and bare near-term/adjectival words being read as
time pressure. The guards now require respectively a recipient object, explicit
sender-to-recipient contact structure, and an action or deadline construction.
The complaint guard also resolves clear recipient direction before considering
third-party subject language.

The same frozen external samples were rerun. All aggregate results above were
unchanged, including MASSIVE language patterns and EuroChef+ request, urgency,
and aggressive-warmth summaries; the targeted false positives were exercised by
independent regressions because they were not present as matching rows in the
sample. The public metrics were also unchanged: acts macro-F1 0.9362, REQUEST
F1 0.9778, and REQUEST precision 1.0. A semantic comparison against the first
hardening output found no changes across official-input observations, profiles,
identity, threading, authored-region, evidence, provenance, or scope outputs.

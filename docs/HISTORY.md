# Development history

This repository starts from a single commit. The project was built in a private
repository whose history contains the undistributed evaluation dataset, so that
history cannot be published. The table lists its 48 commits, for context.

Functional hardening came after these commits, while preparing the release. It is
described in the [release notes](../RELEASE_NOTES.md).

Nothing here can be checked from this repository alone. The commit identifiers
refer to the private repository, and experiment records that name a commit mean
these. CI times are the start of the first GitHub Actions run for that commit;
12 commits had none, either because CI did not exist yet or because they were
pushed together with later work.

Times are UTC and use the committer date. Seven commits (`74f16b4` to `a0b8bfe`)
share one author date after a rebase, so only their committer dates and CI times
show their order. Earlier rebases also changed identifiers. Records may cite the
old ones, whose contents are identical:

| Cited as | Listed as |
|---|---|
| `d42d03f` | `fcd06e5` |
| `427d40d` | `bee2775` |
| `0aa8571` | `b5ce79f` |
| `4ed06ae` | `1fa34f1` |
| `a8d78f4` | `63ca04a` |

| Commit | Committed (UTC) | First CI run (UTC) | Subject |
|---|---|---|---|
| `6c00d07` | 2026-08-14 14:54 | none | feat: establish validated end-to-end baseline |
| `cf52964` | 2026-08-14 19:49 | none | feat: implement identity, authored-region, and thread resolution |
| `25d5803` | 2026-08-14 20:11 | none | build: add reproducible Docker execution |
| `93dbb96` | 2026-08-15 06:52 | none | feat: add calibrated multilingual tone and act inference |
| `6222913` | 2026-08-15 06:56 | none | docs: document architecture and implementation decisions |
| `e5e838a` | 2026-08-15 08:34 | none | feat: add directional profiles, diagnostics, and submission hardening |
| `8379d25` | 2026-08-15 10:08 | none | fix: use reference language for public subgroup evaluation |
| `46ed6e4` | 2026-08-15 13:42 | 2026-08-15 13:43 passed | ci: add deterministic quality gate |
| `b721bc5` | 2026-08-15 14:27 | none | feat: harden multilingual tone inference with conservative guards |
| `f9eadd1` | 2026-08-15 15:05 | 2026-08-15 15:05 passed | test: add sealed adversarial lockbox and multilingual eval harness |
| `990d673` | 2026-08-15 17:31 | 2026-08-15 17:31 passed | test: evaluate llm shadow challengers |
| `339bf26` | 2026-08-15 18:11 | 2026-08-15 18:11 passed | feat: add prediction-specific tone evidence |
| `1fed822` | 2026-08-15 18:53 | 2026-08-15 18:54 passed | fix: score repeated recipient chases as high urgency |
| `5aeb2f1` | 2026-08-15 19:05 | 2026-08-15 19:05 passed | test: strengthen cross-layer identity invariants |
| `3595c2c` | 2026-08-15 19:21 | 2026-08-15 19:21 passed | feat: add ordinal confidence and diagnostic scoping |
| `5a208cc` | 2026-08-15 19:34 | 2026-08-15 19:34 passed | test: audit temporal trends and structural relations |
| `8d058c0` | 2026-08-15 21:27 | 2026-08-15 21:28 passed | refactor: consolidate submission boundaries, diagnostics, and release hygiene |
| `ba359c6` | 2026-08-16 06:45 | 2026-08-16 06:47 passed | test: harden adversarial threading invariants |
| `4d2960c` | 2026-08-16 07:32 | 2026-08-16 07:32 passed | experiment: evaluate prompt alignment for llm shadow |
| `d507125` | 2026-08-16 07:51 | none | refactor: centralize tone scoring boundaries |
| `1d9472c` | 2026-08-16 08:34 | 2026-08-16 08:36 passed | docs: finalize project documentation |
| `63d8f37` | 2026-08-16 14:16 | 2026-08-16 14:16 passed | fix: harden threading and input validation |
| `ff5d1f2` | 2026-08-31 14:14 | none | experiment: evaluate multilingual embeddings for email act classification |
| `fcd06e5` | 2026-09-01 06:22 | none | feat(embeddings): preserve semantic-decision experiments |
| `bee2775` | 2026-09-01 06:23 | none | build(embeddings): add reproducible CPU portability runtime |
| `b5ce79f` | 2026-09-01 06:24 | 2026-09-01 08:55 passed | refactor(embeddings): finalize evaluation architecture |
| `1fa34f1` | 2026-09-01 07:37 | 2026-09-01 08:54 passed | experiment: evaluate embeddings for evidence retrieval |
| `63ca04a` | 2026-09-01 08:41 | 2026-09-01 08:54 passed | experiment: evaluate context-constrained semantic linking |
| `15268db` | 2026-09-01 09:51 | 2026-09-01 09:51 passed | experiment: evaluate semantic deduplication candidates |
| `c299324` | 2026-09-01 10:29 | 2026-09-01 10:31 passed | test: reorganize test suite structure |
| `26faf60` | 2026-09-01 12:58 | 2026-09-01 12:58 passed | experiment: freeze hybrid verification protocol |
| `4a639b0` | 2026-09-01 13:35 | 2026-09-01 13:35 passed | experiment: freeze hybrid verifier implementation |
| `71ceed0` | 2026-09-01 14:04 | 2026-09-01 14:05 passed | experiment: freeze hybrid benchmark |
| `925ea79` | 2026-09-01 14:44 | 2026-09-01 14:45 passed | experiment: close hybrid semantic verification |
| `35a1ec2` | 2026-09-01 14:59 | 2026-09-01 14:59 passed | docs: close embedding evaluation program |
| `74f16b4` | 2026-09-01 15:48 | 2026-09-01 15:54 passed | experiment: freeze graph identity hybrid protocol |
| `e7e936f` | 2026-09-01 16:37 | 2026-09-01 16:37 passed | experiment: freeze graph identity hybrid implementation |
| `d8867dc` | 2026-09-01 17:48 | 2026-09-01 17:48 passed | experiment: freeze graph identity hybrid benchmark |
| `4607499` | 2026-09-01 18:14 | 2026-09-01 18:14 passed | experiment: close graph identity hybrid development |
| `8d2731b` | 2026-09-01 18:22 | 2026-09-01 18:23 passed | docs: synthesize graph identity hybrid results |
| `ef050e8` | 2026-09-01 18:34 | 2026-09-01 18:35 passed | docs: polish repository navigation and consistency |
| `a0b8bfe` | 2026-09-01 18:34 | 2026-09-01 18:38 passed | docs: tighten embedding program wording |
| `f807960` | 2026-09-01 18:51 | 2026-09-01 18:51 passed | refactor: simplify low-risk repository internals |
| `9ad6728` | 2026-09-01 19:44 | 2026-09-01 19:44 passed | docs: add reviewer-first embedding closeout summary |
| `ccb2fb2` | 2026-09-01 19:45 | 2026-09-01 19:45 passed | test: guard embedding program closeout consistency |
| `bd5bd7d` | 2026-09-01 19:52 | 2026-09-01 19:52 passed | docs: disambiguate graph identity development result |
| `8f8b6d4` | 2026-09-01 19:55 | 2026-09-01 19:55 passed | Merge pull request #1 from melika-kheirieh/reviewer/embedding-closeout-readability |
| `762c0ce` | 2026-09-01 20:09 | 2026-09-01 20:09 passed | docs: clarify production path wording |

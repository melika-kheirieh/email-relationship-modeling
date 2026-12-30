# What changed for publication

This public release contains the code, tests, experiment records and historical
results of a project developed in a private repository. The original repository
and its history are kept private and unchanged, because the history contains a
dataset that is not redistributed.

## Removed

- The original messages, scope ledger, labels and dataset statistics.
- The eight output files derived from those messages.
- The supplied task specification, tone rubric and metrics document.
  [`CONTRACTS.md`](CONTRACTS.md) replaces them in this project's own words.

## Added

- A 25-message demonstration fixture and its outputs ([`DATASET.md`](../DATASET.md)).
- [`historical_quality_report.json`](evaluation/historical_quality_report.json),
  the original evaluation report. It holds aggregates and hashes, with no message
  text, names or addresses. Its organisation identifier was replaced.
- A [provenance page](evaluation/README.md) that links the report to the code
  versions, with tests that it names the published code and that the README quotes
  the report's metrics exactly.
- [`HISTORY.md`](HISTORY.md), the timeline of the private commits.

## Changed

- Tests that relied on counts from the original dataset now use counts and
  expectations written by reading the demo messages
  (`tests/production/test_demo_expectations.py`). They record one request that the
  rules miss. The scorer is checked against metrics calculated by hand. A separate
  test labels messages with the pipeline's own predictions. It covers label loading
  and exit codes, not quality.
- Test sentences that repeated wording from the original messages were reworded.
  The tested behaviour and assertions are the same.
- `tools/run_full.sh` no longer runs the scorer, because it has no labels.
- Two sentences in [`embeddings/FINAL.md`](embeddings/FINAL.md) were restored to
  their final private wording, which an earlier copy had missed.
- Names and links that identified the originating organisation, and local
  filesystem paths, were made neutral. So were identifiers, domains and an example
  subject line that came from the original dataset.
- Four sentences in `experiments/llm_shadow/dev_cases.jsonl` that also occur in the
  original messages were reworded. Case IDs, labels and expectations are unchanged,
  and the deterministic baseline still gives the recorded metrics. The recorded LLM
  scores belong to the original wording and were not rerun. The file's SHA-256 was
  `a7d2bbd451d88b5355e3d0ca9aace2aa621eb50082b78973ef9a3621f40b17c5` and is now
  `da7173f3df3da1dcf79e8c40be31853f83adfcbeb043371ef1f61c6398fcc3c5`.
- The README was shortened. Details moved to the design note, development notes and
  provenance page.

The code differs from the last private commit through the functional hardening in
the [release notes](../RELEASE_NOTES.md), neutral names, and one reworded comment.
The [provenance page](evaluation/README.md) records the private check that the
historical results are unchanged.

The phrase rules were not changed for publication. They are lists of
short cues such as "that was our error" or "geen haast". Many of them occur in the
original messages or rubric, because the rules were developed against that data.
They are kept as linguistic rules: removing them would change the pipeline.

## Frozen experiment records

No benchmark label, measured value, gate decision or status was changed. Making
names and paths neutral did change the bytes of 20 checksummed records, so their
checksums were recomputed. The seals here therefore show that the published files
are intact. They do not prove when the originals were frozen. The originals can be
matched to the private repository with this table.

| Record | Original | Published |
|---|---|---|
| `docs/embeddings/hybrid/verified_semantic_deduplication/DEVELOPMENT.md` | `1110e99126b573fee996ee20278bdf57db035c61c6a7418aff7be4e19bc72659` | `26351d2eb4b845b3fbe16a92ff06b91228909a2f7ea438416b269b1c03336cda` |
| `experiments/embeddings/hybrid/graph_identity_verified_retrieval/FINAL.json` | `2936154f4e7b1ceb00279a2963c94d45be598a8f87594d6dac871ee73f3624db` | `83f7f903eced715d5316523a38338a6436fa9722e47242f767f7279f2951b722` |
| `experiments/embeddings/hybrid/graph_identity_verified_retrieval/benchmark_manifest.json` | `2b6106b6db5683caf1fa3985304a7dc4e3629fee7d8fcd7386561b5d11b3aff7` | `f17ee605b279e0a03804ba277523f739fe4eedcb04fa93a5aec22631b15f018b` |
| `experiments/embeddings/hybrid/graph_identity_verified_retrieval/evaluation/evaluator_manifest.json` | `5cb8b1abb5b04ca3afe57c9e09cda9ac94392073c09f7619b3b7e4ce2ef932e7` | `bcbb5b77978487cec3260cf4e83b7eb4353acc5bd707a88102f77d518c86b195` |
| `experiments/embeddings/hybrid/graph_identity_verified_retrieval/evaluation/runner.py` | `0bde9cc02acf5f311c36e006e586fedf948e6c2ba3372817181b877318ee7745` | `da4f97efbeadc4319e81983e79266779eec202fd23237f0cb6a829e2d5cabb9e` |
| `experiments/embeddings/hybrid/graph_identity_verified_retrieval/implementation_manifest.json` | `c5a13ef41d1299c8d17543110d6679901e4d07e9388529e229b873778c79c3d4` | `a5083be93d2872a26ecfe723526725388a89efdfd17d5a606a2b1a1179432205` |
| `experiments/embeddings/hybrid/verified_semantic_deduplication/FINAL.json` | `4111e97399770d6db45108c10e8c10b70bddb66334f8c2c3b40e9735121b452d` | `dc640c837a9fc2827e7893b1ede5388e1b2c4aabb3823a1f030799a025741a8e` |
| `experiments/embeddings/hybrid/verified_semantic_deduplication/evaluation/DEVELOPMENT_RESULTS_SHA256.txt` | `40afb8de951e84df1b68fa08774b62e9adc109b5a45a33481bbeca7d164f17cd` | `fdbe91a72ab9693d27fbf2181c652a6cfaba9722a0dc87e711e25a4aeea90223` |
| `experiments/embeddings/hybrid/verified_semantic_deduplication/evaluation/development_run_manifest.json` | `2d4f0bdf80cec89702ae83c7a3c118d825eb347b4fe15af875be11512c27faeb` | `f87bb88e686b1f8ce8c9f709747dbc7bbd1aeca4476a9d9253fdb31d2ea89e52` |
| `experiments/embeddings/semantic_decision/01_prototype_margin/data/FINAL_DIAGNOSTIC_SHA256.txt` | `0138820535588375b4b1ab0956d9a62de4dcfcdc3afc527f24080bcd2fb157af` | `604c84e3fa894759791e96ed93441ba2ad1e065598a9f6efded66e0f453a9dbe` |
| `experiments/embeddings/semantic_decision/02_encoder_comparison/THRESHOLD_POLICY_AMENDMENT.json` | `1bfadb3c9b65547c5097bbbd4ff5e7e7cc50015f8b56f0a631f361bbaa9ec2a0` | `8bb9a347dec56b5d6bcb598f9de690941d0518b94414c54ebc5db8da48be46d8` |
| `experiments/embeddings/semantic_decision/02_encoder_comparison/data/DATA_SHA256.txt` | `be3d0382d53117d32a5cb8db628f899c0f2ee25dc5fffef3ee5df2b80e2b25ed` | `62b3f899a02088e71d28b45cd06dcdcd7f7a894e09d6a0cb6354a55460680a2d` |
| `experiments/embeddings/semantic_decision/02_encoder_comparison/data/scenario_families.json` | `672d01566dc69f4b8d209e69ebb5aedcd419bf80f1b9b0cd0873f2b0e4a1fe7b` | `4c0e6dd56daac1af3f0d6d03ea214ef327f1668bcb30f9c5b03e82e45636f410` |
| `experiments/embeddings/semantic_decision/02_encoder_comparison/freeze_manifest.json` | `6008bac1d4d547ee683d8689fddced399b0d0f38435fc022dfcd1e39b29e01f6` | `97f3dcdeaa889a7520532d7390a35b0594cc67d93128dbcd0a77893d9adc0817` |
| `experiments/embeddings/semantic_decision/02_encoder_comparison/freeze_manifest.phase_b.amended.json` | `13af1d97aa3bdaaabffe778e7d5ff577230b9ca062fe39731d30a6e3af216413` | `ec83e54ee48754aad402d496e774807c9893fb5487a04c8f34b703688870727b` |
| `experiments/embeddings/semantic_decision/02_encoder_comparison/freeze_manifest.phase_b.json` | `31b20baf8901694fcad959ff7baea5849ff7f4ae3acfb655b638577b5cfea1af` | `e897f8666de8720c1d8aecb6c5be63b087c7dd44ca9fc8d9ddd377b0f1dbd7f5` |
| `experiments/embeddings/semantic_decision/02_encoder_comparison/freeze_manifest.phase_b.superseded_before_model_screen.json` | `31b20baf8901694fcad959ff7baea5849ff7f4ae3acfb655b638577b5cfea1af` | `e897f8666de8720c1d8aecb6c5be63b087c7dd44ca9fc8d9ddd377b0f1dbd7f5` |
| `experiments/embeddings/semantic_decision/02_encoder_comparison/freeze_manifest.phase_c.json` | `30cee6d6838797c9aca74473b19fcb11ee944d2957ed25124dbfeae9e9bb0093` | `5a0dc35fb7a70843c351e8fd3cdcc6f8186a47fb22bb749e400eea5a96361aba` |
| `experiments/embeddings/semantic_decision/FINAL.json` | `a504d267df04dfb224fdb426e0bbb2c4438d1fb1fb3030455ddf685398d50685` | `1109f3009e6da1f545502c1df5df74a4af536818afd43716dfa0eaba3f3f678d` |
| `experiments/llm_shadow/output_schema.json` | `1868544d2caa313f2dc607b794aa8ff1030ee709f4f9d4ca36aa99afcbe26aa5` | `b15ed5e8e512290d5432db55c3193e2c6883894d7de3c9389822fbb33a4caa05` |

Other consequences:

- Historical LLM request and schema fingerprints belong to the original prompts.
  The published prompt headings and schema title differ, so a new remote request
  would not have the same fingerprint.
- The external multilingual preparation script uses a new sampling seed, so its
  samples are not the ones in the historical diagnostic.
- The architecture-migration record no longer lists the original source paths.
- The hybrid finals and the adversarial lockbox stay sealed. They were not opened
  or run for this release.

## Checking this release

```sh
shasum -a 256 -c PACKAGE_MANIFEST.sha256
./tools/run_full.sh
```

Nine tests are skipped on purpose: the sealed adversarial lockbox, and eight that
need local experiment run histories which are not in Git.

# Full Gemma-3-27B development evaluation

Protocol recorded 2026-11-29. The exact-source manuscript and frozen selections
are preserved in commit `6e59ef4`. The remaining research question is whether
semantically equivalent evidence changes the policy differences observed with
exact source identities on AVerImaTeC development.

## Run scope

- Score all 152 development claims under each of five frozen training seeds
  (13, 37, 73, 101, 137) and five policies (fixed, calibrated threshold,
  calibrated expected-F1, uncalibrated expected-F1, and completeness switch).
  This yields 3,800 claim–configuration records, 1,318 distinct ordered
  claim/evidence inputs, and 432 reference questions. Reuse deterministic
  conversions and judgments for identical inputs across configurations.
- Use `google/gemma-3-27b-it` revision
  `005ad3404e59d6023443cb575daa05336842228a` with BF16 weights and organizer
  prompts, parser, image scoring, and aggregation at
  `f6f361d2fc5a0ab7d3ea282e2beced56b928e1bd`. Preserve the generation
  configuration and set a repeatable seed per claim reference and ordered
  evidence input. Record software, hardware, input hashes, and timings.
- Use excerpts from the frozen exporter, which limits raw text to 1,500
  characters and sets a ten-item cap. The organizer paper describes a
  1,500-token limit. The study evaluates evidence and verdicts, with question
  generation and justification outside its scope.
- Compare official reference evidence with frozen retrieved excerpts and compute
  evidence-gated verdict accuracy from the frozen verifier labels. Both formal
  tests stay sealed. The 294 available reference images can enter the organizer
  scorer. Every frozen selected evidence item is text, so this experiment
  cannot establish visual retrieval performance. Human adjudication is unavailable.
- Preserve both threshold conventions. Use the published convention
  (image rating ≥8, evidence recall ≥0.3 for the verdict gate) as the main
  semantic readout. Record the pinned code/notebook convention (image rating ≥9,
  verdict recall >0.4) as a sensitivity check. The source is the [shared-task
  paper, §2.4](https://aclanthology.org/2026.fever-1.6/).
- A claim with an empty selected set receives zero evidence credit. Preserve
  raw judge text and parse output. Exclude malformed and out-of-range pair
  references from matching and count them. Record invalid image ratings and
  missing match headers with the raw outputs. Infrastructure exceptions stop
  inference before a score is saved. These development-adapter rules prevent
  the upstream exception fallback from assigning a perfect rating.

## Execution and recovery

1. Match the annotation and frozen artifact hashes, check the full workload
   and image assets, and hash all local checkpoint shards and processor files.
   The previous two-claim pilot verified BF16 loading on the RTX 4090 with CPU
   offload. Its four calls took about 21 minutes, so allow roughly 8–9 days of
   continuous runtime as an initial planning estimate. Judge output lengths,
   image calls, and uptime will affect the actual duration.
2. Run via `experiments/scripts/start_averimatec_semantic_full.ps1` using
   the existing workstation environment. Store checkpoints, logs, and results
   in `tmp/averimatec-semantic-full/`. Start with the pilot's weight-placement
   budgets of 19 GiB GPU and 37 GiB host memory. Model files and inputs are
   local. A machine-wide mutex prevents duplicate runs through the launcher.
3. Save references and distinct scores atomically. Resume with the same
   launcher and run directory after shutdown or a recoverable error. The
   manifest verifies identities before cached results are reused. Leave
   completed units in place and retry incomplete units. Record failures and
   any changes to executable scoring rules. A restart after a reboot requires
   the same launch command.

## Analysis and delivery

1. Reconcile all 3,800 rows with the frozen claim, seed, and policy identifiers.
   Recompute both threshold rules from raw judge ratings and check every
   aggregate. Inventory invalid matches, formatting failures, empty sets,
   image calls, and exceptions. Retain the case-to-judgment mapping and hashes.
2. Report mean semantic evidence recall and gated verdict accuracy for all
   five policies with seed means. For semantic recall under the published
   rule, test four fixed paired contrasts: threshold versus fixed, calibrated
   expected-F1 versus threshold, calibrated versus uncalibrated expected-F1,
   and switch versus threshold. Average seed-specific differences within
   claim, resample 152 claims jointly for 10,000 draws with a fixed seed, and
   report Bonferroni-adjusted intervals across the four contrasts. These
   intervals describe claim uncertainty for the five frozen training seeds.
   The pinned-code rule and verdict gates are descriptive checks.
3. Quantify how frequently semantic matching recovers evidence among outputs
   with zero exact-source overlap. Report the denominators and bound the
   interpretation to the frozen development outputs and annotated references.
   Treat ambiguous or mixed outcomes as such. Inspect source inputs and raw
   judgments for format and bookkeeping consistency.
4. Integrate verified results into `paper/paper.tex` and its included
   sections. Update the abstract, external evaluation, discussion, limitations,
   conclusion, and reporting appendix as warranted. Keep exact-source
   diagnostics and their original comparisons. Produce a compiled reading
   PDF, validate its layout and references, and test a fresh source bundle.
   Keep benchmark content and raw judgments in local research artifacts.

Completion requires the full case inventory, reproducible statistics, and a
rebuilt, checked manuscript. The publication decision depends on the evidence
and target venue. Author declarations and submission remain author actions.

## Execution record

- 2026-11-29, 13:56 Dhaka time. Started the full offline worker. The runner
  rehashed every checkpoint file against the verified pilot manifest and
  started claim ordinal 0 after loading all 12 BF16 shards. Logs and current
  progress are under `tmp/averimatec-semantic-full/`.
- 2026-11-29, 14:00 Dhaka time. The first reference generation completed in
  176 seconds. Full scoring is in progress.
- The full-size reporting fixture verified the required coverage, both
  threshold rules, the four paired comparisons, and table generation. The
  project test suite passed all 163 tests.
- The launcher runs the reporting script after inference and generates
  `verified_report.json` and `semantic_results.tex` from the actual judgments.
  The `Finish Gemma 27B study` follow-up in this thread checks recovery and
  carries verified findings through manuscript revision and package validation.
- 2026-12-02, 17:52 Dhaka time. Restarted the worker after a Windows reboot
  using the existing run directory. All 436 distinct judgments and 49
  reference checkpoints survived. The scorer's SHA-256 matched the original
  manifest. The last checkpoint was saved at 17:47.
- 2026-12-06, 13:54 Dhaka time. Paused at the author's request with 919 of
  1,318 distinct judgments and 106 reference checkpoints saved. The worker
  and its follow-up were stopped. Resume from these checkpoints when the
  author asks to start again.
- 2026-12-06, 14:40 Dhaka time. Resumed at the author's request. The worker
  validated the original run manifest, reused the 919 saved judgments and
  106 reference checkpoints, and began case 2,639 of 3,800. The scheduled
  follow-up was restored.
- 2026-12-07, 15:50 Dhaka time. Paused at the author's request with 1,065
  of 1,318 distinct judgments and 123 reference checkpoints saved. The worker
  and scheduled follow-up were stopped. Resume when the author asks.
- 2026-12-08, 08:37 Dhaka time. Resumed at the author's request. The worker
  reused the saved checkpoints and began case 3,058 of 3,800. The scheduled
  follow-up was restored (automation ID `666b3679-4dfd-4f77-9397-2740e7faaeff`).
- 2026-12-09, 02:42 Dhaka time. Resumed after the Windows reboot at 20:25 on
  December 8. The worker reused 1,127 distinct judgments and 130 reference
  checkpoints, then began case 3,234 of 3,800.
- 2026-12-09, 18:36 Dhaka time. Relaunched after another Windows reboot.
  The last boot was at 03:31. There were 1,130 distinct judgments and 131
  reference checkpoints saved at relaunch.
- 2026-12-09, 18:43 Dhaka time. Paused at the author's request with 1,131
  of 1,318 distinct judgments and 131 reference checkpoints saved.
  The worker and scheduled follow-up were stopped.
- 2026-12-09, 18:45 Dhaka time. Resumed at the author's request. The worker
  reused the 1,131 saved judgments and began case 3,252 of 3,800. The scheduled
  follow-up was restored (automation ID `c1d9f591-ab33-4f12-be32-a5155659f9b3`).
- 2026-12-11, 02:37 Dhaka time. Completed 3,800 development cases using
  1,318 distinct evidence sets, 152 reference checkpoints and 432 reference
  conversions. The report replay reproduced the original report byte for
  byte. Generation totaled 237.1 hours across the saved calls.

## Verified findings

| Policy | Semantic recall | Published-rule gated verdict | Repository-rule gated verdict | Positive semantic recall among zero exact overlap |
|---|---:|---:|---:|---:|
| Fixed top-k | 8.65% | 3.16% | 2.76% | 94 / 613 |
| Calibrated threshold | 4.82% | 1.84% | 1.84% | 60 / 657 |
| Calibrated expected-F1 | 9.05% | 4.21% | 2.89% | 106 / 600 |
| Uncalibrated expected-F1 | 17.03% | 11.84% | 9.47% | 166 / 558 |
| Completeness switch | 8.74% | 3.68% | 2.76% | 99 / 607 |

Recall agrees under the two threshold rules. The calibrated-minus-uncalibrated
recall effect is −7.98 percentage points with an adjusted interval of
[−12.07, −4.04]. Calibration raises exact-source F1 and reduces the mean
set size from 9.93 to 3.20. The larger uncalibrated sets have higher recall
under both evidence definitions. The comparison combines calibration and
set size. Of 3,035 claim–seed–policy outputs with no exact match, the judge
credits a reference match in 525 (17.3%).

There are 382 image calls with reference images, seven rejected evidence
pairs, and nine nonnumeric image ratings. The evaluator can award
reference-side recall to a textual match when either side has no images.
The frozen selections consist entirely of text, and human adjudication was
unavailable. The organizer's [published evaluation](https://aclanthology.org/2026.fever-1.6/)
reports limited human agreement for text-only evidence against multimodal
references. Results apply to the frozen development comparisons.

The raw artifacts remain in `tmp/averimatec-semantic-full/`. To verify the
report and table directly from these files, run the following from the root
of the project.

```powershell
& experiments/.venv-workstation/Scripts/python.exe -X utf8 experiments/scripts/build_averimatec_semantic_report.py --run tmp/averimatec-semantic-full
```

| File | SHA-256 |
|---|---|
| `manifest.json` | `379094c2368c6e8e27e8d7bee8b2268d532c782b587df1e50fcc3f557f6495bf` |
| `scores.json` | `22f336f92b778f835ff4527951d06d7187ddc090fb81eb91bc905f0c5612798f` |
| `verified_report.json` | `4ff789fcadd9c2dbfc47ad055c3df40a85530c189c4a1c3502a501c7db2fa143` |
| `paper/generated/semantic_results.tex` | `cc0c73dcd49160b43676ec62b849b526fcfa78495f083ae3e7437e66fafce46e` |

The report includes the five seed-specific policy aggregates, all four
paired recall contrasts and hashes for every reference and score artifact.

## Manuscript verification

On 2026-12-11, updated the main manuscript, methods, results, discussion,
limitations, conclusion, and reporting appendix. Table 15 gives all five
policy scores under both threshold conventions and the four adjusted
recall intervals. The exact-source decisions remain documented in the
original results and gate table. The 27-page PDF was rendered and inspected.
The fresh IJMIR source extraction rebuilt to the same PDF text after
whitespace normalization. Both builds passed without unresolved citations,
references, or overfull boxes. All 163 tests and bytecode compilation passed.
The [rendered reference audit](semantic_reference_audit/audit.md) checked
52 registered DOIs against the retained registry evidence and reference ledger.

| Artifact | SHA-256 |
|---|---|
| `paper/output.pdf` | `5449b149847050507d518d6999fe46d69517e250822bc6ee0d7820ec6392cf07` |
| `paper/ijmir-source.zip` | `c6ceb586201547df6ee3d2ea21d8f5a2f7d4c849448c969a53d35402cc5a37ee` |

The source archive includes the editable manuscript, bibliography, class
and style files, and all seven figures. Its LaTeX environment requires
`sttools` as documented in `paper/README.md`. Author contribution
confirmation, reviewer access arrangements, and any venue-specific
submission edits are author-facing follow-up tasks.

The experiment follow-up was turned off after the delivery checks passed.

## Reviewer-facing revision, 2026-12-17

The abstract and introduction now foreground the evidence-budget trade-off.
The experimental design distinguishes the frozen exact-source decision rules
from the later semantic evaluation. The results compare recall with recall
and report the previously saved semantic precision and F1 as descriptive
checks. The fixed policy's semantic F1 is a point estimate, with no
superiority test attached. There was no new judging, fitting, or tuning.

The descriptive means below use the repository-rule precision and F1 in
each score checkpoint. Join `scores.json` to its `score_file`, retain
all repeated uses of each checkpoint, group by the policy suffix of
`configuration`, and average each metric over 760 claim-seed outputs per
policy. The source file hashes are listed above. This averages the F1 of
each case, since taking the harmonic mean of the two policy-level averages
can give a different result.

| Policy | Semantic precision | Semantic recall | Semantic F1 |
|---|---:|---:|---:|
| Fixed top-k | 8.82% | 8.65% | 4.04% |
| Calibrated threshold | 12.04% | 4.82% | 2.02% |
| Calibrated expected-F1 | 8.08% | 9.05% | 3.48% |
| Uncalibrated expected-F1 | 4.71% | 17.03% | 3.81% |
| Completeness switch | 8.85% | 8.74% | 3.26% |

The diagnostic contributes evidence about the precision-recall trade-off.
The semantic evaluator judged text-only selections, and the study lacks
human validation of these judgments. Reviewer access to the analysis code,
frozen inputs, and a compact set of permitted supporting outputs still
requires the authors' release decision.

All 27 revised pages were rendered and inspected. The IJMIR archive built
from a fresh extraction and matched the canonical PDF text after whitespace
normalization. The [reference audit](reviewer_reference_audit/audit.md)
checked all 52 rendered DOIs against the retained metadata and ledger.

| Current artifact | SHA-256 |
|---|---|
| `paper/output.pdf` | `9cb44379bb4c475440d29fdad84bafa0dc23d6cb7057dcb8c9cc0f359296709f` |
| `paper/ijmir-source.zip` | `5c7142c81ec3ac9d08c9a6f6eb8617499e412961670e625b8dd7473113ebb306` |

## Results presentation revision, 2026-12-17

The revised article is titled *How Much Evidence Is Enough? Retrieval and
Calibration Trade-offs in Multimodal Fact-Checking*. The overview diagram
shows the shared pipeline and the distinct evaluation outcomes. The main
calibration figure uses the exact-source selector table and the repository-rule
semantic means documented above. Semantic F1 remains descriptive. Detailed
tables and diagnostic figures are in a numbered technical appendix.

The seed-13 case table uses the first matching record in the frozen
`prepared_validation/reachability.claims.jsonl` order for each rule in the
appendix. It joins the locked policy records and selected candidate IDs with
development annotations, reference checkpoints, and `scores.json`. The cases
summarize source material and are illustrations of scoring behavior.

| Case | Claim ID | Policy | Items | Exact recall | Semantic recall | Score checkpoint prefix |
|---|---|---|---:|---:|---:|---|
| Compact exact match | `67ccd00b35531374f6d0bbf4` | Expected-F1 | 1 | 1.0 | 0.0 | `eefb8a2b` |
| Compact exact match | `67ccd00b35531374f6d0bbf4` | Uncalibrated expected-F1 | 9 | 1.0 | 0.0 | `0a9a2744` |
| Different URL | `678a1258e2f02e5f498301f3` | Fixed | 3 | 0.0 | 1.0 | `4a218192` |
| Missing annotated source | `678bd52de2f02e5f4984441f` | Fixed | 3 | 0.0 | 0.0 | `24b01710` |

The article and declarations occupy 14 pages before the references.
All 27 pages in the complete reading copy were rendered and reviewed. The
canonical and freshly extracted archive builds matched after text whitespace
normalization. Both final logs were free of undefined references and overfull
boxes. The rendered [reference audit](reviewer_reference_audit/audit.md)
again checked 52 DOIs against the retained metadata and ledger. The revision
uses existing outputs and includes no new model inference or human judging.

| Current artifact | SHA-256 |
|---|---|
| `paper/output.pdf` | `4f7de23c32d8c9cfeb3d7c66b6eb286705b74b41b2f0fe169fba481c42750d34` |
| `paper/ijmir-source.zip` | `c44cc5adec767e6193321dfbee51099b458a6d816ab2a827a174370d5b93e963` |

### Final title

The manuscript and PDF metadata now use *Adaptive Evidence Selection in
Multimodal Fact-Checking Under Retrieval and Calibration Constraints*.
The extracted LaTeX bundle rebuilt to matching text. The title page was
checked visually and the complete PDF still has 27 pages.

| Artifact | SHA-256 |
|---|---|
| paper/output.pdf | 852348ddb0b158e8306863f64064406b7433b9b3ad45e7be64ae93a633601868 |
| paper/ijmir-source.zip | 31a5e8c119ce2a1bdcd7acc75fba9bdbf5e90e0974693dc94b850920ea4f3e3e |

### Main article and Online Resource 1

The main PDF is 15 pages overall, with the references beginning on page 12
after the article and declarations. Related work, methods, design, and results
prose were condensed. The comparison table, retrieval and calibration figures,
three illustrative cases, and the verdict results remain in the article.
The separate nine-page Online Resource 1 retains the parameter grids, detailed
checks, and technical appendix. All eight figures and 24 tables from the
combined manuscript remain across the two PDFs.

Both source documents built independently from a fresh archive extraction.
Their extracted text matched the canonical builds. The final logs contain no
undefined references or overfull boxes, and the reference audit passed for all
52 entries. Both PDFs were rendered and visually checked.

| Artifact | SHA-256 |
|---|---|
| paper/output.pdf | 39192c900d157e23904b5c64e23fd1f42c30bb0016e699cb51c62166f7232609 |
| paper/ESM_1.pdf | 850a8ff706596c50a369fe68f3ebb3291f5971986094f4a54225c020d4810633 |
| paper/ijmir-source.zip | 285904f1235f5ee4e67a85d0254976e9d32c50e0347afd682b1eedf3fcb4ab5f |

### Pre-submission methods and availability corrections

The article, Supplement A.1, and Figure A5 now show the nonempty prefix
range and top-1 fallback for thresholding. Supplement A.1 distinguishes
the diagnostic and repaired-packet MOCHEG search settings. The manuscript
and supplement direct code and supporting-results enquiries to the
corresponding author. The coauthors still need to approve the access
arrangement and submission declarations.

The manuscript abstract, main figures, results, discussion, conclusion,
and bibliography are unchanged. Both PDFs rebuilt from the extracted
archive with matching rendered text and no unresolved references or
overfull boxes. All 52 references passed the rendered reference audit.
The main PDF has 16 pages including references, with the main article
and declarations ending on page 12. Online Resource 1 has nine pages.

| Artifact | SHA-256 |
|---|---|
| paper/output.pdf | f4bb34ba2e559a1942a7a5a9e5e8e2364d5529ec2a4ef90b65ef05d68a383105 |
| paper/ESM_1.pdf | 28062cfb63d18f12bcea0deffb6565626cadce7202a8ef052f7f93795cde5581 |
| paper/ijmir-source.zip | 978cb9461f473a6083eedd5aedf5278d639630d7731495fb0ebd2513fa596d58 |

### Author contributions

The main article records Sabbir Hossain's responsibility for study design,
implementation, experiments, analysis, and manuscript preparation, and
Firoz Ahmed's supervision. The extracted source archive rebuilt to matching
PDF text. The declarations remain on page 12. The supplement is unchanged.

| Artifact | SHA-256 |
|---|---|
| paper/output.pdf | 981cbcdd4291810c8ad1352b5c725a421cd50e920cad361b1e17a3d1923e6a1f |
| paper/ijmir-source.zip | 3a6854a467546c6a4188b8f482e0f50622e8451ab6cec88a8fa9e8bd7aafadfb |

### Main results presentation and cross-benchmark comparison

The article presents semantic precision, recall, mean claim-level F1, and
both gated-verdict conventions together for all five policies. The displayed
means were checked by joining 3,800 saved output rows to 1,318 distinct
score checkpoints. The four paired recall contrasts are retained. The main
article again notes the positive exact-source switch effect in all five
AVerImaTeC seeds, alongside its adjusted interval and output size. It also
reports the text-only and image-only diagnostic contrasts from Supplement
Table A2.

A new compact table shows the expected-F1 versus thresholding changes in
F1 and selection size within each benchmark. The class-wise verifier
table is transposed to fit one column. The main PDF has 16 pages, with
the article and declarations ending on page 12. The extracted archive
rebuilt to matching text for both the main PDF and the existing nine-page
supplement. The rendered reference audit passed all 52 entries.

| Artifact | SHA-256 |
|---|---|
| paper/output.pdf | 66d6bcc81c910986094377ddbe1297af335b3c612750901fdd2e3472c3a59d0e |
| paper/ESM_1.pdf | 28062cfb63d18f12bcea0deffb6565626cadce7202a8ef052f7f93795cde5581 |
| paper/ijmir-source.zip | afc23c1ab90a59b9b138eda166b2bbe00a37d4fcf7724d0e5683c9eaaad9d390 |

### Main-article MOCHEG diagnostic figure

Figure 2 combines the existing original-packet reachability strata with
five paired perturbation effects. The plotting source embeds the original
precision values from the saved validation_reachability.csv and
robustness_effects.csv, and those values were checked directly against
the CSV files. The caption identifies the post hoc subgroup and descriptive
bootstrap intervals. No new inference, training, or experiments were run.

The identified wording issue in Section 6.3 (shared packets, with rankings
computed from their respective scores) and the rounding of the upper
AVerImaTeC bound in Table 11 (+3.90 pp) were also corrected. All previous
figures are byte-identical and table content was preserved apart from
that rounding correction. The supplement is unchanged.

The main PDF has 16 pages, with declarations and references beginning
their final transition on page 13. The extracted archive rebuilt to
matching PDF text for both documents, and all 52 references passed the
rendered reference audit. All main pages were visually checked.

| Artifact | SHA-256 |
|---|---|
| paper/output.pdf | a4ed2f8b5fbea305daf9c7a0b77510798ffc16f624d9ce33869485c36a579311 |
| paper/ESM_1.pdf | 28062cfb63d18f12bcea0deffb6565626cadce7202a8ef052f7f93795cde5581 |
| paper/ijmir-source.zip | 5d99135c504ed612b62997394b4b1f44ca619fba1d7c67706050deb6f05d12fe |

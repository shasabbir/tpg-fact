# Main paper

The canonical manuscript is `paper.tex`. The main submission PDF is `output.pdf`.
Online Resource 1 is `ESM_1.pdf`, built from `supplement.tex`.
The archived v1 build is `publication-v1-source.zip`. See `v1.md` for the release scope.
The current manuscript uses the Springer Nature double-column template for
the *International Journal of Multimedia Information Retrieval* (IJMIR).
It reports a retrieval-conditioned, calibration-aware evidence-selection study
on a locked MOCHEG population and in one independently frozen AVerImaTeC
organizer-store evaluation. Both formal-test annotation sets remain sealed.

## Build

From this directory, build the manuscript and supplement independently.

```powershell
pdflatex -interaction=nonstopmode -halt-on-error paper.tex
bibtex paper
1..3 | ForEach-Object { pdflatex -interaction=nonstopmode -halt-on-error paper.tex }
1..2 | ForEach-Object { pdflatex -interaction=nonstopmode -halt-on-error supplement.tex }
```

Use a LaTeX distribution with AMS, `sttools`, and the standard packages
loaded by the two documents. The manuscript uses the included Springer Nature
class, style, and 52-entry cited bibliography. The reference audit is in
`../research/external_confirmation/reviewer_reference_audit/`.

## IJMIR source bundle

`ijmir-source.zip` contains flattened LaTeX for the article and a separately
buildable `supplement/` directory. It includes the rendered figures and the
editable sources for the study diagram, policy diagram, calibration trade-off figure,
and MOCHEG diagnostic figure.

```powershell
python build_ijmir_source.py --out ../tmp/ijmir-upload
Compress-Archive -Path ../tmp/ijmir-upload/* -DestinationPath ijmir-source.zip -Force
```

The main PDF is 16 pages overall. The article and declarations finish on
page 13, where the references begin. The nine-page Online Resource 1 contains
additional reporting and accompanies the main PDF as a separate upload. See the
[IJMIR guidelines](https://link.springer.com/journal/13735/submission-guidelines)
for article length and supplementary-material requirements.

The manuscript records both authors’ contributions. Before submission, confirm
affiliations and correspondence details, funding and competing interests, and
approval of the final files.
The declarations direct code and supporting-results enquiries to the corresponding
author. Confirm which files can be shared and the approved access route.

## Source of reported results

- Frozen confirmation configuration: `../experiments/configs/publication_confirmation.yaml`
- Retrieval outputs: `../experiments/outputs/publication_confirmation/retrieval/`
- Repaired candidate packet: `../experiments/outputs/publication_confirmation/retrieval_candidates/`
- Selector outputs: `../experiments/outputs/publication_confirmation/selector_base/`
- Completeness-switch outputs: `../experiments/outputs/publication_confirmation/completeness_switch/`
- Stronger-verifier outputs: `../experiments/outputs/publication_confirmation/verifier/`
- Compact reporting bundle: `../research/publication_confirmation/final_results.json`
- Prespecified gate reports: `../research/publication_confirmation/retrieval_gate.md`, `selector_gate.md`, and `verifier_gate.md`
- Publication readiness report: `../research/publication_confirmation/manuscript_readiness.md`
- Full diagnostic source bundle: `../research/calibration_corrected_study/`
- Reachability analysis: `../research/calibration_corrected_study/validation_reachability.csv`
- MOCHEG diagnostic figure source: `figures/mocheg_diagnostics.py` (its values match the reachability and robustness CSVs)
- Partition-level selector analysis: `../research/calibration_corrected_study/partition_selector_results.csv`
- Absolute robustness analysis: `../research/calibration_corrected_study/robustness_absolute.csv`
- External freeze manifest: `../experiments/outputs/external_confirmation/averimatec/train_only.freeze.json`
- Locked external records: `../experiments/outputs/external_confirmation/averimatec/locked_development/claim_records.jsonl`
- Independently recomputed external report: `../experiments/outputs/external_confirmation/averimatec/reporting/external_results.json`
- External result narrative and artifact hashes: `../research/external_confirmation/results.md`
- External calibration, target loss, and policy disagreement: `../research/external_confirmation/one_shot_diagnostics.json`
- Regeneration instructions, evidence map, and venue checklist: `../research/external_confirmation/one_shot_delivery.md`
- Full Gemma-3-27B evaluation and artifact hashes: `../research/external_confirmation/semantic_27b_run.md`
- Frozen generated semantic table: `generated/semantic_results.tex`
- Manuscript semantic table with descriptive precision and F1: `sections/averimatec_semantic_table.tex`
- Reviewer revision and case provenance: `../research/external_confirmation/semantic_27b_run.md`

The claims are scoped to the reported development populations and frozen
evidence-selection protocols. AVerImaTeC reports exact-source diagnostics,
class-wise verifier results, and Gemma-3-27B semantic recall and
evidence-gated verdict accuracy on all 3,800 frozen outputs.

# llm-ie-repeatability

Data and code for **"Repeatability and configuration sensitivity of large language models in clinical information extraction"** (Y. Azami et al., manuscript under review).

The study measures two properties of language-model entity extraction:

- **Repeatability**: whether identical requests return identical output.
- **Configuration sensitivity**: how much output changes when the instruction wording or the demonstrations change.

It covers three systems:

- Qwen2.5-7B-Instruct served locally (4-bit NF4, batch size one, T4 GPU);
- GPT-4o-mini (`gpt-4o-mini-2024-07-18`) through the OpenAI API;
- a fine-tuned XLM-RoBERTa encoder.

The corpora are E3C (English and French) and MedMentions ST21pv.

## Contents

```
data/records/   one JSON record per generation, exactly as written by the generation scripts
data/SHA256SUMS checksums of the record files
code/generation scripts that produced the records (Google Colab, T4 GPU or OpenAI API)
code/analysis   scripts that compute the reported results from the records
code/figures    scripts for Figures 1 and 2
results/        result tables computed from the records (manifest.json holds the main study)
```

## Records

| File | Records | What it holds | Paper |
|---|---|---|---|
| `generations.jsonl.gz` | 3,190 | Main grid: local model on E3C (16 configurations), hosted model on E3C and MedMentions (8 configurations), and the scope intervention (558) | Sections 3.3–3.6, 4 |
| `encoder.jsonl.gz` | 930 | Encoder passes: 5 training seeds, repeated inference | Sections 3.2, 4.7 |
| `batching_control.jsonl` | 294 | Additional identical baseline runs of the local model, batch size one | Section 4.1 |
| `batching.jsonl` | 120 | Batch-composition probe, first run (20 documents) | Sections 3.7, 4.2 |
| `batching_rerun_final.jsonl` | 288 | Batch-composition probe, confirmatory rerun (48 documents) | Sections 3.7, 4.2 |
| `e2_fingerprint.jsonl` | 715 | Hosted baseline sent five times per document, with `system_fingerprint` and timestamps | Sections 3.8, 4.1 |
| `e3a_hosted.jsonl` | 1,430 | Hosted model, added wordings W1–W5 and demonstration draws (seeds 3–7) | Sections 3.9, 4.3 |
| `e3b_local.jsonl` | 598 | Local model, added wordings W1–W3 and draws (seeds 3–5), with 40 check runs of the baseline | Sections 3.9, 4.3 |

**Duplicate lines in `e3a_hosted.jsonl`.** The file has 1,484 lines because an interrupted run was resumed and 54 requests were sent again. The analysis keeps the last successful record for each `run_id`, which gives 1,430.

Each record of the main grid carries the following fields:
- configuration (`config`), document identifier and corpus;
- the raw model output (`raw_output`);
- the parsed and offset-resolved entities, and the gold entities;
- schema validity and failure mode;
- token counts, token log-probabilities, timing and the demonstrations used (`shot_ids`).

Hosted records also carry the returned model version. The fingerprint rerun also records `system_fingerprint` and prompt-cache use.

## Corpora

The corpus texts are not redistributed here. Two scripts download them from their official sources and write the split files that the other scripts read:
- `code/generation/01_prepare_e3c.py` downloads E3C Layer 1 (Fondazione Bruno Kessler, Creative Commons licence) and keeps its official train/test split.
- `code/generation/04_medmentions.py` downloads MedMentions ST21pv (CC0).

## Reproducing the results

- **Main study.** `code/analysis/main_analysis.py` computes the main study's quantities from `generations.jsonl` and `encoder.jsonl` and writes `manifest.json` (included in `results/`).
- **Span resolution.** `code/analysis/span_resolver.py` is the word-bounded span resolver used for every entity set.
- **Revision analyses.** `code/analysis/revision_analyses.py` holds the analyses added in revision, in the order they were run:
  - retention per arm and failure modes;
  - paired per-document tests;
  - token-level agreement;
  - the batch-composition probe;
  - the fingerprint rerun;
  - the added wordings and draws.

  Set `DATA_DIR` to the folder with the records and the corpus split files.
- **Holm correction.** `code/analysis/holm_extended_orderings.py` applies the Holm correction to the comparisons after levels were added.

Intervals are percentile bootstrap intervals over documents (seed 20260908). Paired comparisons use the Wilcoxon signed-rank test with Holm correction within each family (Section 3.10 of the paper).

## Running the generation scripts

The generation scripts are single Google Colab cells. They read and write a folder on Google Drive (`DRIVE_ROOT`) and resume after interruption.
- **Local model:** needs a T4 GPU, `torch`, `transformers`, `accelerate` and `bitsandbytes`. The added-level runs used torch 2.14.1+cu130 and transformers 5.24.1.
- **Hosted model:** needs the `openai` package. The API key is typed in at run time and is not stored.

`gpt-4o-mini-2024-07-18` is scheduled to be retired from the OpenAI API on 14 January 2027, so the hosted requests cannot be repeated after that date. The released records are the reference.

## Contact

Youssef Azami, L3IA Laboratory, Sidi Mohamed Ben Abdellah University, Fes, Morocco.

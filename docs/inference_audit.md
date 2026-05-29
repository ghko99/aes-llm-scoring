# Inference Audit

Audit inference outputs before using them for metric reports.

## Required Metadata

- Model checkpoint or adapter path.
- Tokenizer revision.
- Prompt template version.
- Decoding settings.
- Dataset split and row count.
- Output file path.

## Checks

- Verify all examples have predictions.
- Count missing or out-of-range scores.
- Compare prediction distribution with the training label distribution.
- Inspect high-confidence mistakes and parse failures.
- Confirm the metric script consumed the intended prediction file.

## Storage

Keep raw predictions and logs outside Git unless they are synthetic or very small curated examples.

# Loss Debugging Notes

Use this checklist when training with numeric-token or Wasserstein-style loss components.

## Before Training

- Confirm score token ids match the tokenizer used by the model.
- Verify target score ranges and scaling.
- Run a small batch through the dataloader and inspect labels.
- Check that loss weights are logged with the run metadata.

## During Training

Track CE loss and numeric-token loss separately. Sudden divergence often points to score-token mapping, label masking, or mixed-precision instability.

## After Training

Compare score distributions, parse failures, and per-rubric errors before trusting a single aggregate metric. Save a few batch-level debug examples for future regression checks.

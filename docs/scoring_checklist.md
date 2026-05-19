# Scoring Checklist

Use this checklist before running or comparing LLM-based essay scoring outputs.

## Inputs

- Confirm essay text is UTF-8 encoded.
- Verify rubric labels and score ranges match the prompt template.
- Keep personally identifiable source data outside the repository.
- Save the dataset split name with the output file.

## Model Settings

- Record base model name or local model path.
- Save decoding parameters such as temperature, top-p, and max tokens.
- Note prompt template version and any chain-of-thought or rationale setting.

## Outputs

Store raw model responses, parsed scores, parse failures, and aggregate metrics together. This makes scoring drift easier to diagnose when prompts or models change.

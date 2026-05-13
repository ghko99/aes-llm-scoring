# AES LLM Scoring

LLM-based automated essay scoring experiment with numeric-token loss components.

## Main files

- `train.py`: training entry point.
- `inference.py`: inference workflow for a trained model.
- `aes_dataloader.py`: dataset loading helpers.
- `number_tokenizer.py`: numeric token handling utilities.
- `wasserstein_number_token_loss.py`: custom loss implementation.

## Setup

```bash
pip install -r requirements.txt
```

Review dataset paths, model names, and output directories in the scripts before running a new experiment.

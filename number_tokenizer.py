from transformers import PreTrainedTokenizerFast
from typing import List, Union, Tuple
import re
import numpy as np
import torch


# =========================
# Fast 토크나이저용 숫자 토큰 확장
# =========================
class AutoNumberTokenizerFast(PreTrainedTokenizerFast):
    """
    LLaMA/Mistral/Falcon 등 fast tokenizer에서 숫자 토큰을 자동 식별.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        vocab = self.get_vocab()
        self.num_tokens: List[str] = []
        self.num_token_ids: List[int] = []

        for token, idx in vocab.items():
            try:
                _ = self.decode_number_token(token)
                self.num_tokens.append(token)
                self.num_token_ids.append(idx)
            except ValueError:
                pass

        if not self.num_tokens:
            raise ValueError("❌ 숫자 토큰을 vocab에서 찾지 못했습니다.")

        print(f"✅ Found {len(self.num_tokens)} numeric tokens in vocab.")

    def get_num_token_ids(self) -> List[int]:
        return self.num_token_ids

    def get_num_tokens(self) -> List[str]:
        return self.num_tokens

    def decode_number_token(self, token: str) -> float:
        clean_token = token.lstrip("▁")
        return float(clean_token)  # 실패시 ValueError 발생 → 상위에서 걸러짐

    def decode_into_human_readable(
        self,
        ids: Union[List[int], List[List[int]], "np.ndarray", "torch.Tensor"]
    ) -> Tuple[List[str], int, int]:
        decoded = self.batch_decode(ids, skip_special_tokens=True)
        total_invalid = 0
        no_number_preds = 0
        pattern = r"[+-]?[\d,.]*\d"
        for text in decoded:
            matches = re.findall(pattern, text)
            if not matches:
                no_number_preds += 1
                continue
            for m in matches:
                try:
                    float(m)
                except ValueError:
                    total_invalid += 1
        return decoded, total_invalid, no_number_preds
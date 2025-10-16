from number_tokenizer import AutoNumberTokenizerFast
import torch
import torch.nn.functional as F
from torch import Tensor

# =========================
# Wasserstein Number Token Loss (메모리/안정화 버전)
# =========================
class WassersteinNumberTokenLossFast:
    """
    - 숫자 토큰 서브셋만 연산 (메모리 절감)
    - temperature softmax
    - token-id -> number-subindex 매핑 테이블 사용 (O(1))
    - 평균 길이 정규화
    """
    def __init__(self, tokenizer: AutoNumberTokenizerFast, device, order_numbers: bool = True, temperature: float = 2.0):
        self.tokenizer = tokenizer
        self.device = device
        self.temperature = temperature

        vocab = tokenizer.get_vocab()
        vocab_size = len(vocab)

        # 숫자 토큰 매핑
        self.nvocab = torch.full((vocab_size,), float("nan"), device=device)
        hashed_num_tokens = set(tokenizer.get_num_tokens())

        for token, idx in vocab.items():
            if token in hashed_num_tokens:
                self.nvocab[idx] = tokenizer.decode_number_token(token)

        # 숫자 토큰 인덱스/값
        number_mask = ~torch.isnan(self.nvocab)
        self.number_token_indices = torch.nonzero(number_mask, as_tuple=False).squeeze(-1)

        # 정렬 옵션
        if order_numbers:
            num_values = self.nvocab[self.number_token_indices]
            sorted_vals, sorted_idx = torch.sort(num_values)
            self.number_token_values = sorted_vals
            self.number_token_indices = self.number_token_indices[sorted_idx]
        else:
            self.number_token_values = self.nvocab[self.number_token_indices]

        # id -> number-subindex 매핑: 존재하지 않으면 -1
        self.id2num_subindex = torch.full((vocab_size,), -1, device=device, dtype=torch.long)
        self.id2num_subindex[self.number_token_indices] = torch.arange(
            self.number_token_indices.numel(), device=device, dtype=torch.long
        )

        print(f"✅ WassersteinNumberTokenLoss initialized with {len(self.number_token_indices)} number tokens.")

    def forward(self, logits: Tensor, labels: Tensor) -> Tensor:
        if logits.numel() == 0:
            raise ValueError("Logits tensor is empty!")
        if labels.numel() == 0:
            raise ValueError("Labels tensor is empty!")

        # 숫자 토큰 부분만 추출
        number_logits = logits[:, :, self.number_token_indices]  # [B, T, N_num]
        # temperature softmax (분포 스무딩)
        probs = F.softmax(number_logits / self.temperature, dim=-1)

        # 라벨 준비
        labels = labels.masked_fill(labels == -100, 0)
        # 각 라벨이 숫자 토큰이면 서브인덱스(0..N_num-1), 아니면 -1
        label_subidx = self.id2num_subindex[labels]  # [B, T]
        valid = label_subidx.ge(0)  # 숫자 라벨 위치만 유효

        if not torch.any(valid):
            # 숫자 라벨이 아예 없는 배치 → NTL은 0
            return number_logits.new_zeros(())

        # 유효 위치만 one-hot (거대한 full one_hot을 만들지 않기 위해)
        B, T, N = probs.shape
        # gather용 인덱스 텐서
        # target_dist: [B, T, N] zero → valid 위치만 scatter_로 1 설정
        target_dist = torch.zeros_like(probs)  # [B,T,N]
        # 유효 위치 (평탄화 후 scatter)
        # idx_flat: 각 valid 위치마다 (b,t,subidx)를 target_dist에 1로 세팅
        b_idx, t_idx = torch.nonzero(valid, as_tuple=True)
        sub_idx = label_subidx[valid]
        target_dist[b_idx, t_idx, sub_idx] = 1.0

        # 1D Wasserstein (CDF 차의 L1): [B, T]
        cdf_pred = torch.cumsum(probs, dim=-1)
        cdf_tgt  = torch.cumsum(target_dist, dim=-1)
        wdist = torch.sum(torch.abs(cdf_pred - cdf_tgt), dim=-1)  # [B,T]

        # 정규화: number 토큰 개수로 나눠 스케일 안정화
        wdist = wdist / float(N)

        # 유효 위치만 평균
        loss = wdist[valid].mean()
        return loss

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
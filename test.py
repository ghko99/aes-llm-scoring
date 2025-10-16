import csv
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from tqdm import tqdm
from number_tokenizer import AutoNumberTokenizerFast

# =========================
# 설정
# =========================
baseline = True
base_model_name = "meta-llama/Llama-3.1-8B-Instruct"

if baseline:
    adapter_dir = "./llama3-lora"  # baseline LoRA 디렉토리
else:
    adapter_dir = "./llama3-lora-ntl"    # 학습 시 저장한 LoRA/토크나이저 디렉토리

max_seq_length = 1456             # 학습에 사용한 길이와 동일하게

try:
    use_bf16 = torch.cuda.is_bf16_supported()
except Exception:
    use_bf16 = False

device = "cuda" if torch.cuda.is_available() else "cpu"


# =========================
# 토크나이저 / 모델 로드
# =========================
tokenizer = AutoNumberTokenizerFast.from_pretrained(adapter_dir, use_fast=True, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token    
tokenizer.model_max_length = max_seq_length

def load_inference_model():
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
        bnb_4bit_use_double_quant=False,
    )
    base = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model_lora = PeftModel.from_pretrained(base, adapter_dir)
    model_lora.eval()
    return model_lora

model = load_inference_model()
# =========================
# 숫자 토큰(1~9) id 매핑
# =========================
def build_digit_token_id_map(tokenizer):
    """
    1~9에 해당하는 가장 '간단한' 토큰 id를 선택.
    우선순위: '1'~'9' -> '▁1'~'▁9' -> 그 외 숫자 디코드 가능한 첫 토큰
    """
    cand_by_num = {d: [] for d in range(1, 10)}
    vocab = tokenizer.get_vocab()
    for tok, tid in vocab.items():
        try:
            val = tokenizer.decode_number_token(tok)
        except ValueError:
            continue
        if val in range(1, 10) and float(val).is_integer():
            cand_by_num[int(val)].append(tok)

    digit_map = {}
    for d, toks in cand_by_num.items():
        if not toks:
            for t in [str(d), f"▁{d}"]:
                if t in vocab:
                    digit_map[d] = vocab[t]
                    break
            if d not in digit_map:
                raise ValueError(f"숫자 {d} 에 해당하는 토큰을 찾지 못했습니다.")
            continue

        if str(d) in toks:
            chosen = str(d)
        elif f"▁{d}" in toks:
            chosen = f"▁{d}"
        else:
            chosen = toks[0]
        digit_map[d] = vocab[chosen]
    return digit_map  # {1: id, ..., 9: id}


# =========================
# 테스트 추론 + CSV 저장
# =========================
@torch.inference_mode()
def run_test_and_save_csv(
    test_file: str = "test.jsonl",
    out_dir: str = ".",
    max_new_tokens: int = 32,
):
    """
    - test.jsonl의 각 샘플에 대해 생성.
    - 각 샘플 × 생성 스텝 단위로 한 행 작성.
    - 열: sample_idx, gen_pos, label, pred_even_tokens, chosen_token, chosen_token_id, prob_1..prob_9
    - label: 'label' 키 우선, 없으면 'output' 사용.
    - pred_even_tokens: 생성 1번째를 1로 보고 2,4,6,... 번째 토큰만 결합.
    - temperature=0.0, do_sample=False 로 항상 그리디(top-1) 선택.
    """
    ds = load_dataset("json", data_files=test_file)["train"]
    digit_id_map = build_digit_token_id_map(tokenizer)  # {1..9: token_id}

    out_path = Path(out_dir) / f"{Path(adapter_dir).name}_inference.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "sample_idx",
        "gen_pos",
        "label",
        "pred_even_tokens",
        "chosen_token",
        "chosen_token_id",
        "prob_1","prob_2","prob_3","prob_4","prob_5","prob_6","prob_7","prob_8","prob_9",
    ]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for idx, ex in enumerate(tqdm(ds)):
            instruction = ex.get("instruction", "")
            label = ex.get("label", ex.get("output", ""))

            enc = tokenizer(
                instruction,
                return_tensors="pt",
                truncation=True,
                max_length=max_seq_length,
                padding=False,
                add_special_tokens=True,
            )
            input_ids = enc["input_ids"].to(model.device)
            attn_mask = enc["attention_mask"].to(model.device)

            gen_out = model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,                 # 그리디
                temperature=0.0,                 # 항상 top-1
                top_p=1.0,                       # 무의미하지만 명시
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

            gen_ids = gen_out.sequences[:, input_ids.size(1):]  # [1, gen_len]
            gen_len = gen_ids.size(1)
            scores = gen_out.scores                               # 길이 gen_len, 각 텐서는 [1, vocab]

            # 짝수번째(1-indexed: 2,4,6,...) 토큰만 모아 문자열 생성
            even_tokens = []
            for p in range(gen_len):
                if (p + 1) % 2 == 0:
                    even_tokens.append(tokenizer.decode([int(gen_ids[0, p])], skip_special_tokens=True))
            pred_even_tokens = "".join(even_tokens).strip()

            # 각 스텝별 확률 계산 및 CSV 기록
            for p in range(gen_len):
                logits = scores[p].squeeze(0)            # [vocab]
                probs = torch.softmax(logits, dim=-1)    # [vocab]

                chosen_id = int(gen_ids[0, p].item())
                chosen_tok = tokenizer.decode([chosen_id], skip_special_tokens=True)

                row = {
                    "sample_idx": idx,
                    "gen_pos": p + 1,                    # 1-based
                    "label": label,
                    "pred_even_tokens": pred_even_tokens,
                    "chosen_token": chosen_tok,
                    "chosen_token_id": chosen_id,
                }
                # 1~9 확률
                for d in range(1, 10):
                    tid = digit_id_map[d]
                    row[f"prob_{d}"] = float(probs[tid].item())
                writer.writerow(row)

    print(f"✅ CSV 저장 완료: {out_path}")


# =========================
# 실행
# =========================
if __name__ == "__main__":
    run_test_and_save_csv(
        test_file="test.jsonl",
        out_dir="./results",      # 필요 시 변경
        max_new_tokens=16 # 생성 길이 조정
    )

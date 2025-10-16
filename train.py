import numpy as np
import torch
from transformers import (
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    BitsAndBytesConfig,
    EarlyStoppingCallback
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset
from number_tokenizer import AutoNumberTokenizerFast
from wasserstein_number_token_loss import WassersteinNumberTokenLossFast
import random
import numpy as np
import torch
import datetime
from aes_dataloader import LlamaAESCollator
import os

baseline = True

if baseline == False:
    output_dir = "./llama3-lora-ntl"
else:
    output_dir = "./llama3-lora"


current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
project_name = f"{output_dir[2:]}_{current_time}"
os.environ["WANDB_PROJECT"] = project_name

model_name = "meta-llama/Llama-3.1-8B-Instruct"
max_seq_length = 1456
use_bf16 = torch.cuda.is_bf16_supported()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42) # 항상 동일한 난수 사용

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
    bnb_4bit_use_double_quant=False,
)

# =========================
# 토크나이저/모델
# =========================
# 학습엔 일반 토크나이저로 충분 (추론도 동일)
tokenizer = AutoNumberTokenizerFast.from_pretrained(model_name, use_fast=True, trust_remote_code=True)
tokenizer.model_max_length = max_seq_length
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=quant_config,
    device_map="auto",
)

# k-bit 학습 준비
model = prepare_model_for_kbit_training(model)
model.config.use_cache = False

# LoRA
lora_config = LoraConfig(
    r=16,
    lora_alpha=16,
    target_modules=["q_proj","k_proj","v_proj","o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()


# =========================
# 손실 함수 (숫자용 토크나이저는 fast 기반)
# =========================
num_tokenizer = AutoNumberTokenizerFast.from_pretrained(model_name, use_fast=True)

wassertein_token_loss = WassersteinNumberTokenLossFast(
    tokenizer=num_tokenizer,
    device=model.device,
    order_numbers=True,
    temperature=2.0,  # 스무딩
)


# =========================
# Trainer
# =========================
class CustomTrainer(Trainer):
    def __init__(self, *args, ntl_weight: float = 0.3, **kwargs):
        super().__init__(*args, **kwargs)
        self.ntl_weight = ntl_weight

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # 1) 기본 Trainer 경로를 그대로 사용해 base_loss, outputs 확보
        base_loss, outputs = super().compute_loss(
            model, inputs, return_outputs=True, **kwargs
        )

        # 2) ntl_weight==0이면 완전히 base 반환 (기본 Trainer와 비트 단위 동일)
        if self.ntl_weight == 0.0:
            if return_outputs:
                return (base_loss, outputs)
            return base_loss

        # 3) 보조 손실 추가: 로직/라벨스무딩/리덕션/AMP/로깅 경로는 그대로 유지
        logits = outputs.get("logits", None)
        labels = inputs.get("labels", None)
        if logits is not None and labels is not None:
            ntl = wassertein_token_loss(logits, labels)  # ← detach 하지 마세요(진짜로 학습하려면)
            loss = base_loss + self.ntl_weight * ntl
        else:
            loss = base_loss  # logits가 없으면 안전하게 스킵

        # 4) 로깅 일관성
        outputs.loss = loss
        if return_outputs:
            return (loss, outputs)
        return loss


# =========================
# 데이터/학습 파람
# =========================
train_dataset = load_dataset('json', data_files="./aes_dataset/train.jsonl")['train']
valid_dataset = load_dataset('json', data_files="./aes_dataset/valid.jsonl")['train']
data_collator = LlamaAESCollator(tokenizer, max_seq_length=max_seq_length)

trainer_args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=4,
    num_train_epochs=10,
    logging_strategy="steps",
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    bf16=use_bf16,
    fp16=(not use_bf16),
    report_to="wandb",
    remove_unused_columns=False,
    gradient_checkpointing=False,  # 느리면 False로 바꿔보세요
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    seed=42,
)

if baseline == False:
    print("✅ NTL 방식으로 학습합니다.")
    trainer = CustomTrainer(
        model=model,
        args=trainer_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=data_collator,
        ntl_weight=0.3,  # 숫자 토큰 손실 가중치 (0이면 일반 Trainer와 동일)
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
else:
    print("⚠️ Baseline LoRA (without NTL)로 학습합니다.")
    trainer = Trainer(
        model=model,
        args=trainer_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
    )

trainer.train()
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)
print("✅ LoRA fine-tuning finished!")

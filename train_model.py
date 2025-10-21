import os
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer
from peft import LoraConfig, get_peft_model
import wandb
from pathlib import Path

# =============== 配置部分 ===============
MODEL_NAME = "/home/wangzh/code-space-a6000/Huchenfeng-AI/models/Qwen2.5-7B-Instruct"
OUTPUT_DIR = "./qwen2.5-huchenfeng-lora"
MAX_SEQ_LEN = 1024
BATCH_SIZE = 2
NUM_EPOCHS = 1
LR = 2e-4
WANDB_PROJECT = "Qwen2.5-FineTune-huzi-ai"
WANDB_RUN_NAME = "huchenfeng-finetune"

# =============== 初始化 WandB ===============
WANDB_API_KEY = os.environ.get('WANDB_API_KEY')
wandb.login(key=WANDB_API_KEY)
wandb.init(project=WANDB_PROJECT, name=WANDB_RUN_NAME, config={
    "learning_rate": LR,
    "epochs": NUM_EPOCHS,
    "batch_size": BATCH_SIZE,
    "max_seq_len": MAX_SEQ_LEN,
})

# =============== 加载数据集 ===============
dataset = load_dataset("wangzh12023/HuChenFeng-live-dialogue", split="train")

# =============== 加载模型与分词器 ===============
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=False,
    use_fast=False,
    local_files_only=True
)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype="auto",
    device_map="auto",
    local_files_only=True
)

# =============== 数据格式化函数 ===============
def formatting_func(example):
    """将对话列表转换为 Qwen 模型训练格式"""
    return tokenizer.apply_chat_template(
        example["messages"], 
        tokenize=False,
        add_generation_prompt=False
    )

# =============== 配置 LoRA ===============
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# =============== 检查是否有已保存的 checkpoint ===============
checkpoint_dirs = sorted(Path(OUTPUT_DIR).glob("checkpoint-*"), key=lambda x: int(x.name.split("-")[1]))
start_epoch = 0
resume_from_checkpoint = None

if checkpoint_dirs:
    latest_checkpoint = str(checkpoint_dirs[-1])
    resume_from_checkpoint = latest_checkpoint
    # 从 checkpoint 名称推断已训练的 epoch（假设每 epoch 保存一次）
    steps = int(checkpoint_dirs[-1].name.split("-")[1])
    steps_per_epoch = len(dataset) // (BATCH_SIZE * 8)  # gradient_accumulation_steps=8
    start_epoch = steps // steps_per_epoch
    print(f"📂 恢复训练从 checkpoint: {latest_checkpoint} (Epoch {start_epoch})")
else:
    print("🆕 从头开始训练")

# =============== 训练配置 ===============
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=8,
    warmup_steps=100,
    learning_rate=LR,
    num_train_epochs=NUM_EPOCHS,
    fp16=True,
    logging_steps=10,
    save_steps=500,
    save_total_limit=3,
    report_to="wandb",
    run_name=WANDB_RUN_NAME,
    save_strategy="steps",
    load_best_model_at_end=False,
)

# =============== 创建 Trainer ===============
trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=dataset,
    formatting_func=formatting_func,
    peft_config=peft_config,
    args=training_args,
)

# =============== 开始训练 ===============
print(f"🚀 开始训练 (Epochs: {start_epoch} -> {NUM_EPOCHS})")
trainer.train(resume_from_checkpoint=resume_from_checkpoint)

# =============== 保存最终模型 ===============
final_output = os.path.join(OUTPUT_DIR, "final_model")
trainer.model.save_pretrained(final_output)
tokenizer.save_pretrained(final_output)

wandb.finish()
print(f"✅ 训练完成，模型已保存至 {final_output}")
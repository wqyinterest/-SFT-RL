from datasets import Dataset
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, GenerationConfig
from transformers.data.data_collator import DataCollatorMixin
from peft import LoraConfig, TaskType, get_peft_model,PeftModel
from reward_model import RewardModel
import torch
import os
import numpy as np
from reward_model import RewardModel
from reward_train import RewardDataCollator


def process_func(example):
    # 使用Qwen的对话格式构建输入
    conversation = f"<|im_start|>system\n现在你要扮演西游记里的唐僧<|im_end|>\n<|im_start|>user\n{example['instruction']}<|im_end|>\n<|im_start|>assistant\n"
    
    # 对对话部分进行编码
    instruction = tokenizer(conversation, add_special_tokens=False)
    # 对助手响应进行编码
    response_positive = tokenizer(f"{example['positive']}<|im_end|>", add_special_tokens=False)
    response_negative = tokenizer(f"{example['negative']}<|im_end|>", add_special_tokens=False)

    # 组合输入
    input_ids_positive = instruction["input_ids"] + response_positive["input_ids"] + [tokenizer.pad_token_id]
    input_ids_negative = instruction["input_ids"] + response_negative["input_ids"] + [tokenizer.pad_token_id]

    attention_mask_positive = instruction["attention_mask"] + response_positive["attention_mask"] + [1]
    attention_mask_negative = instruction["attention_mask"] + response_negative["attention_mask"] + [1]

    # if len(input_ids_negative) > MAX_LENGTH:
    #     input_ids_negative = input_ids_negative[:MAX_LENGTH]
    #     attention_mask_negative = attention_mask_negative[:MAX_LENGTH]

    # if len(input_ids_positive) > MAX_LENGTH:
    #     input_ids_positive = input_ids_positive[:MAX_LENGTH]
    #     attention_mask_positive = attention_mask_positive[:MAX_LENGTH]

    
    return {
        "positive": input_ids_positive,
        "negative": input_ids_negative,
        "attention_mask_positive": attention_mask_positive,
        "attention_mask_negative": attention_mask_negative,
    }

@torch.no_grad()
def evaluate_reward_model(model, eval_dataset, tokenizer, collator, batch_size=8):
    model.eval()

    dataloader = torch.utils.data.DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator
    )

    pos_scores = []
    neg_scores = []
    losses = []

    for batch in dataloader:
        device = next(model.parameters()).device
        batch = {k: v.to(device) for k, v in batch.items()}

        # ✅ 使用 collator 定义的 key
        pos_rewards, neg_rewards = model(
            positive_input_ids=batch["positive_input_ids"],
            positive_attention_mask=batch["positive_attention_mask"],
            negative_input_ids=batch["negative_input_ids"],
            negative_attention_mask=batch["negative_attention_mask"],
        )

        diff = pos_rewards - neg_rewards
        loss = -torch.log(torch.sigmoid(diff) + 1e-7).mean()

        losses.append(loss.item())
        # 将BFloat16张量转换为float32后再转换为numpy数组
        pos_scores.extend(pos_rewards.float().cpu().numpy())
        neg_scores.extend(neg_rewards.float().cpu().numpy())

    pos_scores = np.array(pos_scores)
    neg_scores = np.array(neg_scores)

    return {
        "eval_loss": float(np.mean(losses)),
        "eval_accuracy": float(np.mean(pos_scores > neg_scores)),
        "eval_margin": float(np.mean(pos_scores - neg_scores)),
        "pos_mean": float(pos_scores.mean()),
        "neg_mean": float(neg_scores.mean()),
    }


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = r"S:\LLM\Model\Qwen\Qwen2___5-0___5B-Instruct"  # 可更改为其他Qwen模型路径，如"Qwen/Qwen-14B-Chat"

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, 
        trust_remote_code=True,
        use_fast=False
    )
    
    # 设置分词器
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.pad_token = tokenizer.eos_token
    
    basemodel = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        output_hidden_states=True
    )
    
    lora_model = PeftModel.from_pretrained(
    basemodel,
    r"S:\LLM\Chat-Huan\output\best_reward_model")
    reward_head_state = torch.load(r"S:\LLM\Chat-Huan\output\best_reward_model\reward_head.bin",map_location="cpu")
    model = RewardModel(
    model=basemodel,   # 原始 Qwen
    lora_config=None    # 因为 LoRA 已经加载
    )

    # 加载 LoRA
    model.model = lora_model

    # 加载 reward_head
    model.reward_head.load_state_dict(reward_head_state)
    model = model.to(device)
    df_test = pd.read_json(r'S:\LLM\Chat-Huan\tangseng_qa_reward_test.json')
    eval_dataset = Dataset.from_pandas(df_test)
    eval_dataset = eval_dataset.map(process_func, remove_columns=eval_dataset.column_names)

    collator = RewardDataCollator(
    tokenizer=tokenizer,
    padding=True,
    max_len=384)

    metrics = evaluate_reward_model(
        model=model,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        collator=collator,
        batch_size=8
    )

    print("📊 Reward Model Evaluation:")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
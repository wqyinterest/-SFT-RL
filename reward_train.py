from datasets import Dataset
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, GenerationConfig
from transformers.data.data_collator import DataCollatorMixin
from peft import LoraConfig, TaskType, get_peft_model
from reward_model import RewardModel
import torch
import os
def save_reward_model(trainer, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    # 1. 保存 LoRA adapter
    trainer.model.model.save_pretrained(output_dir)

    # 2. 保存 reward head
    torch.save(
        trainer.model.reward_head.state_dict(),
        os.path.join(output_dir, "reward_head.bin")
    )

    print(f"✅ Saved LoRA + Reward Head to {output_dir}")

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


class RewardDataCollator(DataCollatorMixin):
    def __init__(self, tokenizer, padding=True, max_len=None):
        self.tokenizer = tokenizer
        self.padding = padding
        self.max_length = max_len
    
    def __call__(self, features):
        # 提取positive和negative样本
        positive_inputs = [f["positive"] for f in features]
        negative_inputs = [f["negative"] for f in features]
        attention_mask_positive = [f["attention_mask_positive"] for f in features]
        attention_mask_negative = [f["attention_mask_negative"] for f in features]
        
        # 找出最大长度
        max_len_positive = max(len(seq) for seq in positive_inputs)
        max_len_negative = max(len(seq) for seq in negative_inputs)
        max_len = max(max_len_positive, max_len_negative)
        
        if self.max_length:
            max_len = max(max_len, self.max_length)
        
        # 对positive样本进行padding
        padded_positive = []
        padded_attention_positive = []
        for seq, mask in zip(positive_inputs, attention_mask_positive):
            if len(seq) < max_len:
                pad_len = max_len - len(seq)
                padded_seq = seq + [self.tokenizer.pad_token_id] * pad_len
                padded_mask = mask + [0] * pad_len
            else:
                padded_seq = seq[:max_len]
                padded_mask = mask[:max_len]
            padded_positive.append(padded_seq)
            padded_attention_positive.append(padded_mask)
        
        # 对negative样本进行padding
        padded_negative = []
        padded_attention_negative = []
        for seq, mask in zip(negative_inputs, attention_mask_negative):
            if len(seq) < max_len:
                pad_len = max_len - len(seq)
                padded_seq = seq + [self.tokenizer.pad_token_id] * pad_len
                padded_mask = mask + [0] * pad_len
            else:
                padded_seq = seq[:max_len]
                padded_mask = mask[:max_len]
            padded_negative.append(padded_seq)
            padded_attention_negative.append(padded_mask)
        
        # 转换为tensor
        return {
            "positive_input_ids": torch.tensor(padded_positive),
            "negative_input_ids": torch.tensor(padded_negative),
            "positive_attention_mask": torch.tensor(padded_attention_positive),
            "negative_attention_mask": torch.tensor(padded_attention_negative),
        }

class RewardTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
    def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
        # 正样本前向传播
        outputs = model(**inputs)
        positive_reward_scores, negative_reward_scores = outputs
        
        # 确保奖励分数是标量
        if positive_reward_scores.dim() > 1:
            positive_reward_scores = positive_reward_scores.squeeze(-1)
        if negative_reward_scores.dim() > 1:
            negative_reward_scores = negative_reward_scores.squeeze(-1)
       


        # 对比损失 (正样本得分应高于负样本)
        loss = -torch.log(torch.sigmoid(positive_reward_scores - negative_reward_scores)).mean()
        # 确保损失是标量
        if loss.dim() > 0:
            loss = loss.mean()
        if num_items_in_batch is not None:
            # 实际样本数（考虑梯度累积）
            actual_batch_size = num_items_in_batch
            
            # 原始批次大小（配置值）
            configured_batch_size = self.args.per_device_train_batch_size * self.args.gradient_accumulation_steps
            
            # 缩放因子
            scale_factor = actual_batch_size / configured_batch_size
            scaled_loss = loss * scale_factor
        else:
            scaled_loss = loss
        
        return (scaled_loss, (positive_reward_scores, negative_reward_scores)) if return_outputs else scaled_loss
    


if __name__ == "__main__":
    # 加载Qwen模型和分词器
    model_path = r"S:\LLM\Model\Qwen\Qwen2___5-0___5B-Instruct"  # 可更改为其他Qwen模型路径，如"Qwen/Qwen-14B-Chat"
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, 
        trust_remote_code=True,
        use_fast=False
    )
    
    # 设置分词器
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        output_hidden_states=True
    )
    
    
    model.enable_input_require_grads()  # 开启梯度检查点时需要
    
    # 加载数据集
    df = pd.read_json(r'S:\LLM\Chat-Huan\dataset\generated_tangsen_qa_reward.json')
    df_train = df.sample(frac=0.9, random_state=42)
    df_test = df.drop(df_train.index)
    df_test.to_json(r'S:\LLM\Chat-Huan\tangseng_qa_reward_test.json', orient='records',  force_ascii=False, indent = 2)
    df_train.to_json(r'S:\LLM\Chat-Huan\tangseng_qa_reward_train.json', orient='records',  force_ascii=False, indent = 2) 
    ds = Dataset.from_pandas(df_train)
    ds = ds.map(process_func, remove_columns=ds.column_names)
    ds_test = Dataset.from_pandas(df_test)
    ds_test = ds_test.map(process_func, remove_columns=ds_test.column_names)
    # 配置LoRA
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        inference_mode=False,
        r=8,
        lora_alpha=32,
        lora_dropout=0.1
    )
    
    model = RewardModel(model, config)
    model.print_trainable_parameters()
    
    # 训练参数
    
    
    datacollator = RewardDataCollator(tokenizer=tokenizer,padding=True,max_len=384)
    # 训练器
    
    

    # 1. 定义评估集（若没有单独评估集，可用训练集子集，或训练时实时计算训练loss）
    # 假设您已划分训练集和验证集：train_dataset（180条）、eval_dataset（20条）
    # 若没有，可临时用训练集前20条作为评估集（仅示例，实际建议用独立验证集）

    # 2. 配置 TrainingArguments
    args = TrainingArguments(
        per_device_train_batch_size=16,
        gradient_accumulation_steps=4,
        logging_steps=10,  # 每10步打印日志（含loss）
        
        # 训练轮数（5轮，共约65步）
        num_train_epochs=3,
        
        # # 评估与保存策略（核心）
        # save_strategy="steps",  # 按步保存（与评估同步）
        # save_steps=1,  # 每10步保存一次（若模型更优则覆盖）
        # save_total_limit=3,  # 最多保留3个检查点（自动删除旧的非最优模型）
        save_strategy='no',

        # 其他参数
        learning_rate=1e-4,
        gradient_checkpointing=True,
        remove_unused_columns=False,
    )

    # 3. 定义 Trainer（使用自定义 RewardTrainer，确保compute_loss正确计算loss）
    trainer = RewardTrainer(
        model=model,
        args=args,
        train_dataset=ds,  # 训练集（180条）
        eval_dataset=ds_test,    # 评估集（20条，用于跟踪loss）
        data_collator=datacollator,  # 自定义数据整理器
    )

    # 4. 开始训练（自动保存最优模型）
    trainer.train()

    # 5. 训练结束后，最优模型已自动加载到 trainer.model 中
    # 可手动保存到指定路径
    save_reward_model(trainer, "./output/best_reward_model")

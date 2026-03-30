import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoTokenizer, BitsAndBytesConfig, AutoModelForCausalLM
from datasets import Dataset
import json
from peft import PeftModel
from tqdm import tqdm
import pandas as pd
import copy

# DPO配置类
class DPOConfig:
    def __init__(self,
                 learning_rate=1e-4,
                 batch_size=4,
                 gradient_accumulation_steps=4,
                 epochs=3,
                 beta=0.1,  # DPO温度参数
                 max_grad_norm=1.0):
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.epochs = epochs
        self.beta = beta
        self.max_grad_norm = max_grad_norm

# DPO数据整理器
def dpo_collator(data, tokenizer):
    """
    数据整理器，处理DPO训练数据
    每个数据项包含：instruction, positive, negative
    """
    queries = [f"<|im_start|>system\n现在你要扮演西游记里的唐僧<|im_end|>\n<|im_start|>user\n{item['instruction']}<|im_end|>\n<|im_start|>assistant\n" for item in data]
    chosen_responses = [item["positive"] for item in data]
    rejected_responses = [item["negative"] for item in data]
    
    # 构建完整输入（配对）
    chosen_inputs = [f"{query} {response}" for query, response in zip(queries, chosen_responses)]
    rejected_inputs = [f"{query} {response}" for query, response in zip(queries, rejected_responses)]
    
    # 编码输入
    chosen_encodings = tokenizer(
        chosen_inputs,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
        padding_side="left"
    )
    
    rejected_encodings = tokenizer(
        rejected_inputs,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
        padding_side="left"
    )
    
    # 移到GPU
    chosen_input_ids = chosen_encodings["input_ids"].to("cuda")
    chosen_attention_mask = chosen_encodings["attention_mask"].to("cuda")
    rejected_input_ids = rejected_encodings["input_ids"].to("cuda")
    rejected_attention_mask = rejected_encodings["attention_mask"].to("cuda")
    
    return {
        "chosen_input_ids": chosen_input_ids,
        "chosen_attention_mask": chosen_attention_mask,
        "rejected_input_ids": rejected_input_ids,
        "rejected_attention_mask": rejected_attention_mask
    }

# DPO损失函数
def dpo_loss(model, ref_model, batch, beta=0.1):
    """
    计算DPO损失
    """

    chosen_input_ids = batch["chosen_input_ids"]
    chosen_attention_mask = batch["chosen_attention_mask"]
    rejected_input_ids = batch["rejected_input_ids"]
    rejected_attention_mask = batch["rejected_attention_mask"]
    with torch.no_grad():
        ref_chosen_outputs = ref_model(
            input_ids=chosen_input_ids,
            attention_mask=chosen_attention_mask,
            return_dict=True
        )
        ref_rejected_outputs = ref_model(
            input_ids=rejected_input_ids,
            attention_mask=rejected_attention_mask,
            return_dict=True
        )
        ref_chosen_log_probs = compute_log_probs(ref_chosen_outputs.logits, chosen_input_ids)
        ref_rejected_log_probs = compute_log_probs(ref_rejected_outputs.logits, rejected_input_ids)

    # 计算chosen和rejected的log概率
    chosen_outputs = model(
        input_ids=chosen_input_ids,
        attention_mask=chosen_attention_mask,
        return_dict=True
    )
    rejected_outputs = model(
        input_ids=rejected_input_ids,
        attention_mask=rejected_attention_mask,
        return_dict=True
    )
    
    # 计算log概率
    chosen_log_probs = compute_log_probs(chosen_outputs.logits, chosen_input_ids)
    rejected_log_probs = compute_log_probs(rejected_outputs.logits, rejected_input_ids)
    # 对logits进行掩码

    chosen_log_ratios = chosen_log_probs - ref_chosen_log_probs
    reject_log_ratios = rejected_log_probs - ref_rejected_log_probs
    chosen_restrain = torch.nn.functional.relu(chosen_log_ratios)

    # 4. 计算DPO损失
    logits = beta * (2 * chosen_log_ratios - reject_log_ratios + chosen_restrain)
    loss = -torch.nn.functional.logsigmoid(logits)
    loss = loss.mean()
    return loss, chosen_log_ratios.mean(), reject_log_ratios.mean(),chosen_restrain.mean()
def compute_log_probs(logits, input_ids):
    """
    计算序列的log概率
    """
    # 移除最后一个token的logits（因为没有对应的下一个token）
    logits = logits[:, :-1, :]
    # 移除第一个token的input_ids（因为它没有对应的logit）
    input_ids = input_ids[:, 1:]
    
    # 计算每个token的log概率
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    
    # 选择每个位置对应真实token的log概率
    log_probs = log_probs.gather(dim=-1, index=input_ids.unsqueeze(-1)).squeeze(-1)
    # 对序列长度求平均
    log_probs = log_probs.mean(dim=1)
    
    return log_probs


# DPO训练函数
def dpo_training(model, ref_model, tokenizer, dataset, config, device):
    """
    实现DPO训练流程
    """
    # 优化器
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    
    # 数据加载器
    from torch.utils.data import DataLoader
    dataloader = DataLoader(
        dataset, 
        batch_size=config.batch_size, 
        collate_fn=lambda x: dpo_collator(x, tokenizer), 
        shuffle=True
    )
    
    # 训练循环
    for epoch in range(config.epochs):
        print(f"Epoch {epoch + 1}/{config.epochs}")
        train_bar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f'Train process')
        
        for batch_idx, batch in train_bar:
            # 计算DPO损失
            loss, chosen_log_ratios, reject_log_ratios, chosen_restrain = dpo_loss(model, ref_model, batch, config.beta)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            
            # 更新参数
            optimizer.step()
            optimizer.zero_grad()
            
            # 打印日志
            train_bar.set_postfix({
                'batch': f'{batch_idx + 1}/{len(dataloader)}',
                'loss': f'{loss.item():.4f}',
                'chosen_log_ratios': f'{chosen_log_ratios.item():.4f}',
                'reject_log_ratios': f'{reject_log_ratios.item():.4f}',
                'chosen_restrain': f'{chosen_restrain.item():.4f}',
            })
            
            if (batch_idx + 1) % 10 == 0:
                print(f"Batch {batch_idx + 1}/{len(dataloader)}, Loss: {loss.item()}")

# 主训练函数
if __name__ == "__main__":
    # 配置DPO
    dpo_config = DPOConfig(
        learning_rate=1e-5,
        batch_size=2,
        gradient_accumulation_steps=4,
        epochs=1,
        beta=0.1,
        max_grad_norm=1.0
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = r"S:\LLM\Model\Qwen\Qwen2___5-0___5B-Instruct"

    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, 
        trust_remote_code=True,
        use_fast=False,
    )

    # 设置分词器
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.pad_token = tokenizer.eos_token

    # 配置量化
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    # 配置LoRA
    peft_config = LoraConfig(
        r=8,
        target_modules=["q_proj",
                        "v_proj",
                        "k_proj",
                        "o_proj",
                        "gate_proj",
                        "down_proj",
                        "up_proj"
                        ],
        task_type=TaskType.CAUSAL_LM,
        lora_alpha=32,
        lora_dropout=0.1
    )

    # 加载基础模型
    basemodel = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        )

    # 加载LoRA适配器（如果有）
    # 这里可以加载之前训练的LoRA适配器
    # lora_model = PeftModel.from_pretrained(basemodel, "path/to/lora/adapter")
    ref_model = copy.deepcopy(basemodel)
    ref_model.eval()
    ref_model = ref_model.to(device)
    # 检查模型是否参数冻结
    for param in ref_model.parameters():
        param.requires_grad = False
    # 使用基础模型进行DPO训练
    model = get_peft_model(basemodel, peft_config)
    model = model.to(device)

    # 打印可训练参数
    def print_trainable_parameters(model):
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        all_params = sum(p.numel() for p in model.parameters())
        print(f"Trainable parameters: {trainable_params}")
        print(f"All parameters: {all_params}")
        print(f"Trainable%: {trainable_params / all_params * 100:.2f}%")

    print_trainable_parameters(model)

    # 加载DPO数据集
    # 处理特定格式的JSON数据，包含instruction、positive、negative字段
    try:
        # 尝试作为完整JSON数组读取
        with open(r"S:\LLM\Chat-Huan\tangseng_qa_reward_train.json", "r", encoding="utf8") as f:
            items = json.load(f)
    except json.JSONDecodeError:
        # 如果失败，尝试逐行读取
        items = []
        with open(r"S:\LLM\Chat-Huan\tangseng_qa_reward_train.json", "r", encoding="utf8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        item = json.loads(line)
                        items.append(item)
                    except json.JSONDecodeError:
                        continue
    dpo_dataset = Dataset.from_list(items)
    print(f"Loaded {len(dpo_dataset)} DPO training samples")

    # 开始DPO训练
    print("Starting DPO training...")
    dpo_training(model, ref_model, tokenizer, dpo_dataset, dpo_config, device)
    
    # 保存模型
    print("Saving model...")
    model.save_pretrained("./dpo_model")
    print("Model saved successfully!")
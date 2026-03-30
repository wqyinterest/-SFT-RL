import torch
from peft import LoraConfig, TaskType
from transformers import AutoTokenizer, BitsAndBytesConfig, AutoModelForCausalLM
from datasets import Dataset
import json
from peft import PeftModel
from ppo_model import PPOModel
from tqdm import tqdm

import torch
import numpy as np


def compute_advantages(
    rewards,          # 即时奖励 (B, T) 或 (T,)
    values,           # 价值预测 (B, T) 或 (T+1,)（含最后状态 V(s_T)）
    dones,            # 终止标志 (B, T) 或 (T,)（1=终止，0=继续）
    gamma=0.90,        # 折扣因子
    gae_lambda=0.95,   # GAE 平滑参数
    method="gae",      # 计算方法："gae" | "td" | "mc"
    normalize=True,   # 是否标准化优势函数
    device="cuda"     # 计算设备
):
    """
    计算 Advantage 函数和 Returns（回报）
    
    参数说明：
    - rewards: 即时奖励序列，形状 (batch_size, seq_len) 或 (seq_len,)
    - values: 价值函数预测，形状 (batch_size, seq_len+1) 或 (seq_len+1,)
              （需包含最后一个状态的价值 V(s_T)）
    - dones: 终止标志，形状同 rewards（1=episode结束，0=继续）
    - gamma: 折扣因子，默认 0.9
    - gae_lambda: GAE 参数，默认 0.95（平衡偏差和方差）
    - method: 计算方法，"gae"（推荐）、"td"（TD残差）、"mc"（蒙特卡洛）
    - normalize: 是否对优势函数标准化（减均值除标准差）
    - device: 计算设备（"cuda" 或 "cpu"）
    
    返回：
    - advantages: 优势函数 (B, T) 或 (T,)
    - returns: 回报 (B, T) 或 (T,)
    """
    # 确保输入为 torch.Tensor 并统一设备
    rewards = torch.as_tensor(rewards, dtype=torch.float32, device=device)
    values = torch.as_tensor(values, dtype=torch.float32, device=device)
    dones = torch.as_tensor(dones, dtype=torch.float32, device=device)
    
    # 处理维度（支持 (T,) 和 (B, T) 两种形状）
    is_batched = (len(rewards.shape) == 2)
    if not is_batched:
        rewards = rewards.unsqueeze(0)  # (1, T)
        values = values.unsqueeze(0)  # (1, T+1)
        dones = dones.unsqueeze(0)      # (1, T)
    
    B, T = rewards.shape  # B=batch_size, T=序列长度
    advantages = torch.zeros_like(rewards, device=device)
    returns = torch.zeros_like(rewards, device=device)
    
    # ----------------------
    # 方法 1: GAE (推荐，PPO 标准)
    # ----------------------
    if method == "gae":
        # 计算 TD 残差 δ_t = r_t + γ*V(s_{t+1})*(1-done_t) - V(s_t)
        # 注意：values 包含 V(s_0) 到 V(s_T)，共 T+1 个元素
        next_values = values[:, 1:]  # V(s_{t+1}), 形状 (B, T)
        current_values = values[:, :-1]  # V(s_t), 形状 (B, T)
        
        deltas = rewards + gamma * next_values * (1 - dones) - current_values
        
        # 逆向累积计算 GAE（从最后一步到第一步）
        advantages = torch.zeros_like(deltas, device=device)
        gae = 0.0
        for t in reversed(range(T)):
            gae = deltas[:, t] + gamma * gae_lambda * (1 - dones[:, t]) * gae
            advantages[:, t] = gae
        
        # 计算 Returns: R_t = A_t + V(s_t)
        returns = advantages + current_values
    
    # ----------------------
    # 方法 2: TD(0) 优势估计（简单但方差大）
    # ----------------------
    elif method == "td":
        next_values = values[:, 1:]
        current_values = values[:, :-1]
        advantages = rewards + gamma * next_values * (1 - dones) - current_values
        returns = advantages + current_values
    
    # ----------------------
    # 方法 3: 蒙特卡洛估计（无偏但方差极大）
    # ----------------------
    elif method == "mc":
        # 计算累积回报（从后往前）
        returns = torch.zeros_like(rewards, device=device)
        discounted_reward = torch.zeros(B, device=device)
        for t in reversed(range(T)):
            discounted_reward = rewards[:, t] + gamma * (1 - dones[:, t]) * discounted_reward
            returns[:, t] = discounted_reward
        # MC 优势 = 回报 - 价值预测
        advantages = returns - values[:, :-1]
    
    # ----------------------
    # 后处理：标准化优势函数
    # ----------------------
    if normalize:
        # 按 batch 和序列维度计算均值和标准差
        adv_mean = advantages.mean(dim=(0, 1), keepdim=True)
        adv_std = advantages.std(dim=(0, 1), keepdim=True) + 1e-8  # 防除零
        advantages = (advantages - adv_mean) / adv_std
    
    # 恢复原始维度（若输入是 1D，则 squeeze 回 1D）
    if not is_batched:
        advantages = advantages.squeeze(0)
        returns = returns.squeeze(0)
    
    return advantages, returns

def collator(data):
    # 1. 提取所有 query 字符串
    queries = [item["query"] for item in data]
    
    # 2. 用 tokenizer 批量编码（左填充 + 自动生成 attention_mask）
    encodings = tokenizer(
        queries,
        return_tensors="pt",
        padding=True,          # 自动填充到批次最长序列
        truncation=True,        # 超长截断（可选，根据模型 max_length）
        max_length=512,         # 最大序列长度（根据模型调整）
        padding_side="left",    
    )
    
    # 3. 移到 GPU（若用 CPU 可去掉 .to("cuda")）
    input_ids = encodings["input_ids"].to("cuda")
    attention_mask = encodings["attention_mask"].to("cuda")
    
    return input_ids, attention_mask

# PPO配置类
class PPOConfig:
    def __init__(self,
                 learning_rate=1e-4,
                 batch_size=4,
                 mini_batch_size=1,
                 gradient_accumulation_steps=4,
                 epochs=3,
                 clip_epsilon=0.2,
                 kl_coeff=0.1,
                 target_kl=0.1,
                 value_coeff=0.5,
                 entropy_coeff=0.01,
                 max_grad_norm=1.0):
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.mini_batch_size = mini_batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.epochs = epochs
        self.clip_epsilon = clip_epsilon
        self.kl_coeff = kl_coeff
        self.target_kl = target_kl
        self.value_coeff = value_coeff
        self.entropy_coeff = entropy_coeff
        self.max_grad_norm = max_grad_norm


# 计算KL散度
def compute_kl(logits_old, logits_new):
    """
    计算两个分布之间的KL散度
    输入尺寸[batch_size, seq_len, vocab_size]
    输出 [batch_size, seq_len]
    """
    log_probs_old = torch.nn.functional.log_softmax(logits_old, dim=-1)
    log_probs_new = torch.nn.functional.log_softmax(logits_new, dim=-1)
    probs_old = torch.nn.functional.softmax(logits_old, dim=-1)
    kl = torch.sum(probs_old * (log_probs_old - log_probs_new), dim=-1)
    return kl


# PPO训练函数
def compute_rewards(scores,kls,kl_coeff):
    """
    计算奖励
    """
    rewards =  kls * kl_coeff
    rewards[:,-1] += scores
    return rewards

def get_dones(batch_output, tokenizer):
    # 建立一个与 rewards 相同形状的 dones 矩阵
    dones = torch.zeros_like(batch_output, dtype=torch.float32)
    
    # 找到每个样本中第一个出现 PAD 的位置，或者序列最后一位
    for i in range(batch_output.shape[0]):
        # 寻找有效 token 的边界
        non_pad = (batch_output[i] != tokenizer.pad_token_id).nonzero()
        if len(non_pad) > 0:
            last_idx = non_pad[-1].item()
            dones[i, last_idx:] = 1.0
        else:
            dones[i, -1] = 1.0 # 如果全是 pad，兜底设为最后一位
    return dones

def masked_mean(x, mask):
    """
    计算掩码为 True 的元素的均值
    """
    return (x * mask).sum() / mask.sum()

def ppo_training(model, tokenizer, dataset, collator, config, device):
    """
    实现PPO训练流程
    """
    # 优化器
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    
    # 数据加载器
    from torch.utils.data import DataLoader
    dataloader = DataLoader(dataset, batch_size=config.batch_size, collate_fn=collator, shuffle=True)
    
    # 生成配置
    generation_kwargs = {
        "min_length": -1,
        "top_k": 0.0,
        "top_p": 1.0,
        "do_sample": True,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "max_new_tokens": 32,
    }
    
    train_bar = tqdm(enumerate(dataloader),total=len(dataloader), desc=f'Train process')    
    for batch_idx, batch in train_bar:
        query_tensors,attention_masks = batch
        with torch.no_grad():
            # 生成响应
            batch_output = model.policy_model.generate(
                input_ids=query_tensors,
                attention_mask=attention_masks,
                **generation_kwargs
            )
            batch_scores = model.get_sequence_rewards(batch_output,attention_masks)
            # batch_response = batch_output[:,query_tensors.shape[1]:]
            full_dones = get_dones(batch_output, tokenizer)
            batch_all_probs, batch_probs,batch_all_values = model.forward_pass(model.policy_model,batch_output,attention_masks)
            ref_all_probs, _, _ = model.forward_pass(model.ref_model,batch_output,attention_masks)

            kls = compute_kl(batch_all_probs, ref_all_probs)
            rewards = compute_rewards(batch_scores,kls,config.kl_coeff)
            # 价值函数第一个加一个0从[2,265]到[2,266] 
            zeros_col = torch.zeros(
                batch_all_values.size(0),  # batch_size
                1,                        # 新增 1 列
                device=batch_all_values.device, 
                dtype=batch_all_values.dtype
            )
            batch_all_values = torch.cat([zeros_col, batch_all_values], dim=1)

            advantages,returns = compute_advantages(rewards,batch_all_values,full_dones)
            # returns = returns[:,len(query_tensors[0]):]
            # advantages = advantages[:,len(query_tensors[0]):]
            mask = torch.zeros_like(returns)
            mask[:,len(query_tensors[0]):] = 1
        
        
        for i in range(config.epochs):
            active_all_probs,active_probs,active_all_values = model.forward_pass(model.policy_model,batch_output,attention_masks)
            # active_all_values = torch.cat([zeros_col, active_all_values], dim=1)
            # 价值函数损失：next_value为我需要的label
            v_pred = active_all_values
            v_pred_clip = torch.clamp(v_pred, returns - config.clip_epsilon, returns + config.clip_epsilon)
            vf_loss1 = (returns - v_pred_clip)**2
            vf_loss2 = (returns - v_pred)**2
            loss_state_value = 0.5 * masked_mean(torch.max(vf_loss1, vf_loss2),mask)
            # loss_state_value = torch.mean((returns - v_pred_clip)**2)
            ratio = torch.exp(active_all_probs - batch_all_probs).sum(dim=-1)
            # advantages = compute_advantages(rewards,active_all_values,full_dones)
            pg_losses = -advantages * ratio
            pg_losses2 = -advantages * torch.clamp(ratio, 1 - config.clip_epsilon, 1+config.clip_epsilon)
            pg_loss = masked_mean(torch.max(pg_losses, pg_losses2),mask)
            loss = pg_loss + config.value_coeff*loss_state_value
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        train_bar.set_postfix({
            'batch': f'{batch_idx + 1}/{len(dataloader)}',
            'loss': f'{loss.item():.4f}',
            'ratio': f'{ratio.mean().item():.4f}',
            'pg_loss': f'{pg_loss.item():.4f}',
            'loss_state_value': f'{loss_state_value.item():.4f}',
            'kl': f'{kls.mean().item():.4f}',
        })

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        
        # 更新参数
        optimizer.step()
        optimizer.zero_grad()
        
        # 打印日志
        if (batch_idx + 1) % 10 == 0:
            print(f"Batch {batch_idx + 1}/{len(dataloader)}, Loss: {loss.item()}")

# 主训练函数
if __name__ == "__main__":
    # 配置PPO
    ppo_config = PPOConfig(
        learning_rate=5e-5,
        batch_size=2,
        mini_batch_size=1, 
        gradient_accumulation_steps=4,
        epochs=3,
        clip_epsilon=0.1,
        kl_coeff=-0.2,
        target_kl=0.1,
        value_coeff=0.5,
        entropy_coeff=0.01,
        max_grad_norm=1.0
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = r"S:\LLM\Model\Qwen\Qwen2___5-0___5B-Instruct"  # 可更改为其他Qwen模型路径，如"Qwen/Qwen-14B-Chat"

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, 
        trust_remote_code=True,
        use_fast=False,
    )

    # 设置分词器
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.pad_token = tokenizer.eos_token



    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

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

    model = PPOModel(
        model = basemodel,
        lora_reward_config=peft_config,
        lora_config=peft_config,

    )

    # 加载 reward_head
    model.reward_head.load_state_dict(reward_head_state)
    model = model.to(device)
    model.print_trainable_parameters()
    items = []

    with open(r"S:\LLM\Chat-Huan\dataset\queries.json", "r", encoding="utf8") as f:
        for line in f:
            items.append(json.loads(line))
    queries_dataset = Dataset.from_list(items)
    # 开始PPO训练
    print("Starting PPO training...")
    ppo_training(model, tokenizer, queries_dataset, collator, ppo_config, device)
    
    # 保存模型
    print("Saving model...")
    model.policy_model.save_pretrained("./rl_model")
    torch.save(model.value_head.state_dict(), "./rl_model/value_head.bin")
    print("Model saved successfully!")
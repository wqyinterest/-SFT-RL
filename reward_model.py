import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM
from peft import LoraConfig, TaskType, get_peft_model

class RewardModel(nn.Module):
    def __init__(self, model, lora_config=None):
        """
        初始化奖励模型
        
        Args:
            model_path (str): Qwen模型路径
            lora_config (LoraConfig, optional): LoRA配置
        """
        super().__init__()
        
        # 加载Qwen模型作为基础编码器
        self.model = model
        
        # 应用LoRA适配器（如果提供）
        if lora_config:
            self.model = get_peft_model(self.model, lora_config)
        
        # 冻结基础模型参数（可选）
        # for param in self.model.parameters():
        #     param.requires_grad = False
        
        # 获取隐藏层大小（根据Qwen模型架构）
        hidden_size = self.model.config.hidden_size
        
        # 获取模型的数据类型
        model_dtype = self.model.dtype
        
        # 奖励头：将隐藏状态映射到标量奖励值
        self.reward_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 4).to(dtype=model_dtype),
            nn.ReLU(),
            nn.Linear(hidden_size // 4, 1).to(dtype=model_dtype)
        )
        
        # 初始化奖励头权重
        nn.init.normal_(self.reward_head[0].weight, std=0.02)
        nn.init.normal_(self.reward_head[2].weight, std=0.02)
        nn.init.zeros_(self.reward_head[0].bias)
        nn.init.zeros_(self.reward_head[2].bias)

    def forward(self, positive_input_ids, negative_input_ids, positive_attention_mask=None, negative_attention_mask=None):
        """
        前向传播，返回序列的奖励分数
        
        Args:
            input_ids (torch.Tensor): 输入token IDs (batch_size, seq_len)
            attention_mask (torch.Tensor): 注意力掩码 (batch_size, seq_len)
            
        Returns:
            torch.Tensor: 奖励分数 (batch_size, 1)
        """
   

        positive_rewards = self.get_sequence_rewards(positive_input_ids, positive_attention_mask)
        negative_rewards = self.get_sequence_rewards(negative_input_ids, negative_attention_mask)

        return positive_rewards, negative_rewards

    def get_sequence_rewards(self, input_ids, attention_mask=None):
        """
        获取序列中每个token位置的奖励预测（用于分析）
        
        Args:
            input_ids (torch.Tensor): 输入token IDs (batch_size, seq_len)
            attention_mask (torch.Tensor): 注意力掩码 (batch_size, seq_len)
            
        Returns:
            torch.Tensor: 每个token的奖励分数 (batch_size, seq_len)
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True
        )
        
        last_hidden_state = outputs.hidden_states[-1]
        return self.reward_head(last_hidden_state[:,-1,:]).squeeze(-1)
    
    def print_trainable_parameters(self):
        """
        打印模型中可训练的参数数量
        """
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.parameters())
        print(f"Total trainable parameters: {trainable_params}")
        print(f"Total parameters: {total_params}")      

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        """
        启用梯度检查点，减少内存使用
        
        Args:
            gradient_checkpointing_kwargs (dict, optional): 梯度检查点的额外参数
        """
        if hasattr(self.model, 'gradient_checkpointing_enable'):
            if gradient_checkpointing_kwargs:
                self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)
            else:
                self.model.gradient_checkpointing_enable()
    
    def enable_input_require_grads(self):
        """
        启用输入梯度检查，用于LoRA训练
        """
        if hasattr(self.model, 'enable_input_require_grads'):
            self.model.enable_input_require_grads()
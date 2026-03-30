import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM
from peft import LoraConfig, TaskType, get_peft_model
from reward_model import RewardModel

class PPOModel(nn.Module):
    def __init__(self, model, lora_reward_config=None, lora_config=None):
        super().__init__()
        """
        初始化PPO模型
        
        Args:
            model: 基础Qwen模型
            lora_reward_config (LoraConfig, optional): 奖励模型的LoRA配置
            lora_config (LoraConfig, optional): 策略模型的LoRA配置
        """
        
        # 加载Qwen模型作为基础编码器
        self.model = model
        
        # 创建参考模型的深拷贝
        import copy
        self.ref_model = copy.deepcopy(model)
        for param in self.ref_model.parameters():
            param.requires_grad = False
        
        self.model_dtype = self.model.dtype

        # 应用LoRA适配器（如果提供）
    
        self.reward_model = get_peft_model(self.model, lora_reward_config)
        # 固定奖励模型的参数
        for param in self.reward_model.parameters():
            param.requires_grad = False
        
        # 创建策略模型
        self.policy_model = get_peft_model(self.model, lora_config)
        
        # 创建价值头
        self.value_head = nn.Sequential(
            nn.Linear(self.model.config.hidden_size, self.model.config.hidden_size // 4).to(dtype=self.model_dtype),
            nn.ReLU(),
            nn.Linear(self.model.config.hidden_size // 4, 1).to(dtype=self.model_dtype)
        )

        # 创建奖励头
        self.reward_head = nn.Sequential(
            nn.Linear(self.model.config.hidden_size, self.model.config.hidden_size // 4).to(dtype=self.model_dtype),
            nn.ReLU(),
            nn.Linear(self.model.config.hidden_size // 4, 1).to(dtype=self.model_dtype)
        )
        
        # 固定奖励头的参数
        for param in self.reward_head.parameters():
            param.requires_grad = False
        
        
        # 冻结基础模型参数（可选）
        # for param in self.model.parameters():
        #     param.requires_grad = False
        
        



    def get_sequence_rewards(self, input_ids, attention_mask=None):
        """
        获取序列中每个token位置的奖励预测（用于分析）
        
        Args:
            input_ids (torch.Tensor): 输入token IDs (batch_size, seq_len)
            attention_mask (torch.Tensor): 注意力掩码 (batch_size, seq_len)
            
        Returns:
            torch.Tensor: 每个token的奖励分数 (batch_size, seq_len)
        """
        outputs = self.reward_model(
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

    def forward_pass(self, model, queries, attention_mask=None):
        """
        前向传播，返回参考模型的输出
        """
        # 获取logits
        outputs = model(queries, attention_mask=attention_mask)
        all_probs = outputs.logits
        probs = all_probs[:,-1,:]
        
        # 获取hidden states并计算价值
        outputs_with_hidden = model(queries, attention_mask=attention_mask, output_hidden_states=True
        )
        last_hidden_state = outputs_with_hidden.hidden_states[-1]
        value = self.value_head(last_hidden_state).squeeze(-1)
        return all_probs, probs, value
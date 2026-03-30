from datasets import Dataset
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForSeq2Seq, TrainingArguments, Trainer, GenerationConfig
from peft import LoraConfig, TaskType, get_peft_model

def process_func(example):
    MAX_LENGTH = 384
    # 使用Qwen的对话格式构建输入
    conversation = f"<|im_start|>system\n现在你要扮演西游记里的唐僧<|im_end|>\n<|im_start|>user\n{example['instruction']}<|im_end|>\n<|im_start|>assistant\n"
    
    # 对对话部分进行编码
    instruction = tokenizer(conversation, add_special_tokens=False)
    # 对助手响应进行编码
    response = tokenizer(f"{example['output']}<|im_end|>", add_special_tokens=False)
    
    # 组合输入
    input_ids = instruction["input_ids"] + response["input_ids"] + [tokenizer.pad_token_id]
    attention_mask = instruction["attention_mask"] + response["attention_mask"] + [1]
    labels = [-100] * len(instruction["input_ids"]) + response["input_ids"] + [tokenizer.pad_token_id]
    
    # 长度截断
    if len(input_ids) > MAX_LENGTH:
        input_ids = input_ids[:MAX_LENGTH]
        attention_mask = attention_mask[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]
    
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }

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
        trust_remote_code=True
    )
    
    model.enable_input_require_grads()  # 开启梯度检查点时需要
    
    # 加载数据集
    df1 = pd.read_json(r'S:\LLM\Chat-Huan\dataset\tangseng_qa.json')
    df2 = pd.read_json(r'S:\LLM\Chat-Huan\dataset\generated_tangseng_qa_generate.json')
    df = pd.concat([df1, df2], ignore_index=True)
    df_train = df.sample(frac=0.9, random_state=42)
    df_test = df.drop(df_train.index)
    df_test.to_json(r'S:\LLM\Chat-Huan\dataset\tangseng_qa_test.json', orient='records',  force_ascii=False, indent = 2)
    df_train.to_json(r'S:\LLM\Chat-Huan\dataset\tangseng_qa_train.json', orient='records',  force_ascii=False, indent = 2) 
    ds = Dataset.from_pandas(df_train)
    tokenized_id = ds.map(process_func, remove_columns=ds.column_names)
    
    # 配置LoRA
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        inference_mode=False,
        r=8,
        lora_alpha=32,
        lora_dropout=0.1
    )
    
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    
    # 训练参数
    args = TrainingArguments(
        output_dir="./output/qwen_lora_finetune",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        logging_steps=10,
        num_train_epochs=3,
        save_steps=100,
        learning_rate=1e-4,
        save_on_each_node=True,
        gradient_checkpointing=True
    )
    
    # 训练器
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized_id,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
    )
    
    # 开始训练
    trainer.train()
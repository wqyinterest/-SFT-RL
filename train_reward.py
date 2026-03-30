import torch
from datasets import Dataset
import json
import pandas as pd

from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoTokenizer, BitsAndBytesConfig, AutoModelForSequenceClassification
from trl import RewardTrainer, RewardConfig

def process_func(example):
    conversation = f"<|im_start|>system\n现在你要扮演西游记里的唐僧<|im_end|>\n<|im_start|>user\n{example['instruction']}<|im_end|>\n<|im_start|>assistant\n"

    chosen = conversation + example["positive"] +'<|im_end|>'
    rejected = conversation + example["negative"] + '<|im_end|>'

    tokenized_chosen = tokenizer(chosen)
    tokenized_rejected = tokenizer(rejected)

    new_example = {}
    new_example["input_ids_chosen"] = tokenized_chosen["input_ids"]
    new_example["attention_mask_chosen"] = tokenized_chosen["attention_mask"]
    new_example["input_ids_rejected"] = tokenized_rejected["input_ids"]
    new_example["attention_mask_rejected"] = tokenized_rejected["attention_mask"]
    return new_example


model_path = r'S:\LLM\Model\Qwen\Qwen2___5-0___5B-Instruct'
tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
tokenizer.padding_side = "right"
tokenizer.pad_token = tokenizer.eos_token
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)
model = AutoModelForSequenceClassification.from_pretrained(model_path,
                                                           num_labels=1,
                                                           quantization_config=bnb_config)
model.config.pad_token_id = tokenizer.pad_token_id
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
    task_type=TaskType.SEQ_CLS,
    lora_alpha=16,
    lora_dropout=0.05
)
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

dataset = pd.read_json(r'S:\LLM\Chat-Huan\dataset\generated_tangsen_qa_reward.json')
df_train = dataset.sample(frac=0.9, random_state=42)
df_test = dataset.drop(df_train.index)
df_test.to_json(r'S:\LLM\Chat-Huan\tangseng_qa_reward_test.json', orient='records',  force_ascii=False, indent = 2)
df_train.to_json(r'S:\LLM\Chat-Huan\tangseng_qa_reward_train.json', orient='records',  force_ascii=False, indent = 2) 
ds_train = Dataset.from_pandas(df_train)
ds_train = ds_train.map(process_func, remove_columns=['instruction', 'positive', 'negative'])
ds_test = Dataset.from_pandas(df_test)
ds_test = ds_test.map(process_func, remove_columns=['instruction', 'positive', 'negative'])



config = RewardConfig(output_dir="./reward_model")
config.num_train_epochs = 1
config.per_device_train_batch_size = 1

trainer = RewardTrainer(
    model=model,
    processing_class=tokenizer,
    args=config,
    train_dataset=ds_train
)
trainer.train()
trainer.save_model("./reward_model")

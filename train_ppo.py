import torch
from peft import LoraConfig, TaskType
from transformers import AutoTokenizer, BitsAndBytesConfig, AutoModelForCausalLM,AutoModelForSequenceClassification
from trl.experimental.ppo import PPOTrainer, PPOConfig, 
from trl import DPOTrainer, DPOConfig
from datasets import Dataset
import json

model_path = r'S:\LLM\Model\Qwen\Qwen2___5-0___5B-Instruct'
tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
tokenizer.padding_side = "right"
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
    lora_alpha=16,
    lora_dropout=0.05
)

policy_model = AutoModelForCausalLM.from_pretrained(model_path,
                                            quantization_config=bnb_config
                                            )
value_model = AutoModelForSequenceClassification.from_pretrained(r"S:\LLM\Chat-Huan\reward_model\checkpoint-180" ,
                                            quantization_config=bnb_config
                                            )

reward_model = AutoModelForSequenceClassification.from_pretrained(r"S:\LLM\Chat-Huan\reward_model\checkpoint-180")


items = []
with open(r"S:\LLM\Chat-Huan\dataset\queries.json", "r", encoding="utf8") as f:
    for line in f:
        items.append(json.loads(line))
queries_dataset = Dataset.from_list(items)


def collator(data):
    queries = []
    for item in data:
        queries.append(tokenizer(item["query"], return_tensors="pt")["input_ids"].squeeze().to("cuda"))
    return queries


ppo_config = PPOConfig(num_train_epochs=3, batch_size=2, mini_batch_size=1)
ppo_trainer = PPOTrainer(args=ppo_config, policy=policy_model,value_model=value_model, reward_model=reward_model, processing_class=tokenizer, train_dataset=queries_dataset,
                         peft_config=peft_config, data_collator=collator)

# generation_kwargs = {
#     "min_length": -1,
#     "top_k": 0.0,
#     "top_p": 1.0,
#     "do_sample": True,
#     "pad_token_id": tokenizer.pad_token_id,
#     "max_new_tokens": 32,
# }

# for batch in ppo_trainer.dataloader:
#     query_tensors = batch

#     response_tensors = ppo_trainer.generate(
#         query_tensors, return_prompt=False,  **generation_kwargs)
#     scores = []
#     for query, response in zip(query_tensors, response_tensors):
#         input_ids = torch.concat([query, response], dim=0)
#         input_ids = torch.unsqueeze(input_ids, dim=0)
#         score = ppo_trainer.model.compute_reward_score(input_ids=input_ids)[0, -1, 0]
#         scores.append(score)
#     stats = ppo_trainer.step(query_tensors, response_tensors, scores)

ppo_trainer.train()

ppo_trainer.save_model("./rl_model_trl")

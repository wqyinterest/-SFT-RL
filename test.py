from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from peft import PeftModel

mode_path = r"S:\LLM\Model\Qwen\Qwen2___5-0___5B-Instruct"
lora_path = r'S:\LLM\Chat-Huan\output\qwen_lora_finetune\checkpoint-27' # 这里改称你的 lora 输出对应 checkpoint 地址
lora_path2 = r'S:\LLM\Chat-Huan\rl_model'
lora_path3 = r'S:\LLM\Chat-Huan\dpo_model'
# 加载tokenizer
tokenizer = AutoTokenizer.from_pretrained(mode_path, trust_remote_code=True)


# 加载tokenizer
tokenizer = AutoTokenizer.from_pretrained(mode_path, trust_remote_code=True)

# 加载模型
model = AutoModelForCausalLM.from_pretrained(mode_path, device_map="auto",torch_dtype=torch.bfloat16, trust_remote_code=True).eval()

# 加载lora权重
model = PeftModel.from_pretrained(model, model_id=lora_path3)

prompt = "你怎么看待孙悟空"

messages = [
        {"role": "system", "content": "假设你是唐僧"},
        {"role": "user", "content": prompt}
]

input_ids = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

# print(input_ids)

model_inputs = tokenizer([input_ids], return_tensors="pt").to('cuda')
generated_ids = model.generate(model_inputs.input_ids,max_new_tokens=512)

generated_ids = [
    output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
]
response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
print(prompt)
print(response)
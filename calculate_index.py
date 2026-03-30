import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from nltk.translate.bleu_score import corpus_bleu
from nltk.tokenize import word_tokenize
import nltk
from peft import PeftModel

# 下载必要的NLTK资源
try:
    # 尝试下载punkt_tab资源
    nltk.download('punkt_tab')
except:
    # 如果失败，尝试下载传统的punkt资源
    nltk.download('punkt')

# 加载数据集
def load_dataset(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 验证数据格式
        if not isinstance(data, list):
            raise ValueError("Dataset should be a list of objects")
        
        # 检查每个数据项是否包含必要字段
        required_fields = ['instruction', 'positive', 'negative']
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                raise ValueError(f"Item {i} should be a dictionary")
            for field in required_fields:
                if field not in item:
                    raise ValueError(f"Item {i} missing required field: {field}")
        
        print(f"Successfully loaded dataset with {len(data)} items")
        return data
    except Exception as e:
        print(f"Error loading dataset: {e}")
        raise

# 计算PPL
def calculate_ppl(model, tokenizer, sentences):
    model.eval()
    total_loss = 0
    total_tokens = 0
    
    # 获取设备
    device = next(model.parameters()).device
    
    with torch.no_grad():
        for sentence in sentences:
            inputs = tokenizer(sentence, return_tensors='pt', padding=True, truncation=True)
            input_ids = inputs.input_ids.to(device)
            labels = input_ids.clone()
            
            # 计算损失
            outputs = model(input_ids, labels=labels)
            loss = outputs.loss
            total_loss += loss.item() * input_ids.size(1)
            total_tokens += input_ids.size(1)
    
    # 计算PPL
    ppl = torch.exp(torch.tensor(total_loss / total_tokens))
    return ppl.item()

# 生成回答
def generate_response(model, tokenizer, instruction, max_length=100):
    # Qwen模型的标准prompt格式
    prompt = f"<|im_start|>system\n现在你要扮演西游记里的唐僧<|im_end|>\n<|im_start|>user\n{instruction}\n"


    prompt += f"<|im_end|>\n<|im_start|>assistant\n"
    inputs = tokenizer(prompt, return_tensors='pt')
    
    # 获取设备
    device = next(model.parameters()).device
    inputs.input_ids = inputs.input_ids.to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            inputs.input_ids,
            max_length=max_length,
            num_return_sequences=1,
            no_repeat_ngram_size=2,
            temperature=0.7
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # 提取生成的回答部分
    if "<|im_start|>assistant\n" in response:
        response = response.split("<|im_start|>assistant\n")[-1].strip()
    # 移除可能的结束标记
    if "<|im_end|>" in response:
        response = response.split("<|im_end|")[0].strip()
    return response

# 计算BLEU分数
def calculate_bleu(references, candidates, tokenizer=None):
    # 分词处理
    if tokenizer:
        # 使用模型的分词器进行分词
        def tokenize_with_model(text):
            return tokenizer.tokenize(text)
        tokenized_references = [[tokenize_with_model(ref)] for ref in references]
        tokenized_candidates = [tokenize_with_model(cand) for cand in candidates]
    else:
        # 对于中文数据，使用字符级分词
        def tokenize_chinese(text):
            # 简单的字符级分词，每个汉字作为一个token
            return list(text)
        tokenized_references = [[tokenize_chinese(ref)] for ref in references]
        tokenized_candidates = [tokenize_chinese(cand) for cand in candidates]
    
    # 计算BLEU-1到BLEU-4
    bleu1 = corpus_bleu(tokenized_references, tokenized_candidates, weights=(1, 0, 0, 0))
    bleu2 = corpus_bleu(tokenized_references, tokenized_candidates, weights=(0.5, 0.5, 0, 0))
    bleu3 = corpus_bleu(tokenized_references, tokenized_candidates, weights=(0.33, 0.33, 0.33, 0))
    bleu4 = corpus_bleu(tokenized_references, tokenized_candidates, weights=(0.25, 0.25, 0.25, 0.25))
    
    return bleu1, bleu2, bleu3, bleu4

def main():
    # 配置
    model_path = r"S:\LLM\Model\Qwen\Qwen2___5-0___5B-Instruct"
    lora_path = r'S:\LLM\Chat-Huan\output\qwen_lora_finetune\checkpoint-27' # 这里改称你的 lora 输出对应 checkpoint 地址
    lora_path2 = r'S:\LLM\Chat-Huan\dpo_model'
    dataset_path = r"S:\LLM\Chat-Huan\tangseng_qa_reward_test.json"
    # 加载lora权重
    # 加载模型和分词器
    print("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model1 = AutoModelForCausalLM.from_pretrained(model_path)
    model2 = AutoModelForCausalLM.from_pretrained(model_path)
    model3 = AutoModelForCausalLM.from_pretrained(model_path)
    model2 = PeftModel.from_pretrained(model2, model_id=lora_path)
    model3 = PeftModel.from_pretrained(model3, model_id=lora_path2)

    # 移动模型到GPU（如果可用）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    
    # 加载数据集
    print("Loading dataset...")
    dataset = load_dataset(dataset_path)
    
    # 数据统计信息
    print(f"Dataset size: {len(dataset)} items")
    # 打印前3个数据项作为示例
    print("\nFirst 3 items in dataset:")
    for i, item in enumerate(dataset[:3]):
        print(f"Item {i+1}:")
        print(f"  Instruction: {item['instruction']}")
        print(f"  Positive: {item['positive']}")
        print(f"  Negative: {item['negative']}")
        print()
    
    # 准备计算PPL的句子
    sentences = []
    for item in dataset:
        # 构建完整的对话，使用Qwen模型的标准格式，与生成回答时保持一致
        full_text = f"<|im_start|>system\n现在你要扮演西游记里的唐僧<|im_end|>\n<|im_start|>user\n{item['instruction']}\n"
        # if item['input']:
        #     full_text += f"\n{item['input']}"
        full_text += f"<|im_end|>\n<|im_start|>assistant\n{item['positive']}<|im_end|>"
        sentences.append(full_text)
    
    PPLS = []
    # 计算PPL
    print("Calculating PPL...")
    for model in [model1, model2, model3]:
        model.to(device)
        ppl = calculate_ppl(model, tokenizer, sentences)
        print(f"Perplexity (PPL): {ppl:.4f}")
        PPLS.append(ppl)
        torch.cuda.empty_cache()
    
    print(f"PPLs: {PPLS}")
    
    # 生成回答并计算BLEU
    print("Generating responses and calculating BLEU...")
    BLEU = []
    for model in [model1, model2, model3]:
        references = []
        candidates = []
    
        for item in dataset:
            # 生成回答
            response = generate_response(model, tokenizer, instruction=item['instruction'])
            candidates.append(response)
            references.append(item['positive'])
        
        # 打印示例
        if len(candidates) <= 3:  # 只打印前3个示例
            print(f"\nExample {len(candidates)}:")
            print(f"Instruction: {item['instruction']}")
            print(f"Input: {item['input']}")
            print(f"Reference: {item['output']}")
            print(f"Generated: {response}")
    
    # � 计算BLEU，使用模型的分词器
        bleu1, bleu2, bleu3, bleu4 = calculate_bleu(references, candidates, tokenizer)
        BLEU.append((bleu1, bleu2, bleu3, bleu4))
        print(f"\nBLEU-1: {bleu1:.4f}")
        print(f"BLEU-2: {bleu2:.4f}")
        print(f"BLEU-3: {bleu3:.4f}")
        print(f"BLEU-4: {bleu4:.4f}")
        torch.cuda.empty_cache()
if __name__ == "__main__":
    main()
    
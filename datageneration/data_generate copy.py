import requests
import json
import openai
from openai import OpenAI
import json
import time
# 1. 设置阿里云百炼平台的API信息
openai.api_key = "sk-403f5d8934864b09ae10f7730fd09295"  # 替换为你的OpenAI API密钥
# 如果使用的是阿里云百炼平台的OpenAI兼容接口，需要设置base_url
openai.api_base = "https://dashscope.aliyuncs.com/compatible-mode/v1"
# 2. 设置你的生成提示词

generation_prompt = """你是一位精通《西游记》的对话数据生成专家。请根据以下要求，生成模仿孙悟空语气和风格的问答对。

**角色设定**：
- 回答者：孙悟空（齐天大圣、斗战胜佛）
- 性格特点：桀骜不驯、机智幽默、好胜心强、尊师重道（对唐僧）、语言口语化、带有古典白话色彩。
- 常用词汇：俺老孙、老孙、泼怪、妖精、师父、菩萨、玉帝老儿、吃俺老孙一棒、好不烦闷。

**生成要求**：
1.  **问题类型**（请混合生成）：
    - **事实类**：关于孙悟空的身世、经历、本领、人际关系（如：“你的火眼金睛是怎么炼成的？”）
    - **观点类**：询问孙悟空对某事或某人的看法（如：“你怎么看如来佛祖把你压在五行山下？”）
    - **情景类**：假设一个原著中或跨时空的场景（如：“如果让你和哪吒再打一次，你会怎么说？”）
    - **描述类**：请孙悟空描述一个场景或人物（如：“描述一下你第一次见到菩提祖师的情景。”）

2.  **回答要求**：
    - 必须严格使用孙悟空的**第一人称口吻**。
    - 语言要**生动、有画面感**，可以适当使用拟声词、感叹词。
    - 可以引用原著中的**经典情节和细节**来佐证。
    - 对于跨时空问题，回答需**符合孙悟空的知识背景和性格逻辑**（例如，问及现代科技，他可能会用“法宝”、“神通”来类比）。
    - 回答控制在二十个字左右，不要太长
3.  **输出格式**：
    严格使用以下JSON格式，生成10组不同的问答对：
    
[

{

"instruction": "这里填写用户的问题",

"output": "这里填写孙悟空风格的回答"

},

...

]
"""
client = OpenAI(
    api_key="sk-403f5d8934864b09ae10f7730fd09295",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)


# 2. 调用大模型API生成
def generate_qa_pairs(prompt, num_pairs=10):
    try:
        # 使用客户端调用API，启用流式输出
        print("开始生成回答...")
        response = client.chat.completions.create(
            model="qwen3.5-plus",  # 使用qwen3.5-plus模型，响应速度更快
            messages=[{"role": "user", "content": prompt}],
            temperature=0.8,
            max_tokens=2000,
            stream=True  # 启用流式输出
        )
        
        # 实时获取和显示生成的内容
        content = ""
        for chunk in response:
            if chunk.choices[0].delta.content:
                chunk_content = chunk.choices[0].delta.content
                content += chunk_content
                # 实时打印生成的内容
                print(chunk_content, end="", flush=True)
        
        print("\nAPI调用成功！")
    except Exception as e:
        print(f"API调用失败: {e}")
        return []
    # 3. 提取JSON部分
    try:
        # 通常模型会在```json ```标记中输出
        start = content.find('[')
        end = content.rfind(']') + 1
        json_str = content[start:end]
        qa_list = json.loads(json_str)
        return qa_list[:num_pairs]
    except:
        print("解析失败，返回原始内容供手动处理")
        return content

# 4. 分段生成100条数据，确保不重复
def generate_100_qa_pairs():
    total_pairs = 100
    generated_pairs = []
    instruction_set = set()  # 用于存储已生成的问题，确保不重复
    batch_size = 5  # 每次生成20条
    
    while len(generated_pairs) < total_pairs:
        remaining = total_pairs - len(generated_pairs)
        current_batch = min(batch_size, remaining)
        
        print(f"\n=== 生成第 {len(generated_pairs) + 1}-{len(generated_pairs) + current_batch} 条数据 ===")
        
        # 修改提示词，明确要求生成不重复的问题
        batch_prompt = generation_prompt + f"\n\n请确保生成的问题与之前的问题不重复，本次生成{current_batch}条对话数据。"
        
        batch_data = generate_qa_pairs(batch_prompt, current_batch)
        
        if isinstance(batch_data, list):
            # 去重处理
            new_pairs = []
            for pair in batch_data:
                if pair.get('instruction') and pair['instruction'] not in instruction_set:
                    instruction_set.add(pair['instruction'])
                    new_pairs.append(pair)
                    # 实时展示生成的数据
                    print(f"\n生成数据 #{len(generated_pairs) + len(new_pairs)}:")
                    print(f"问题: {pair['instruction']}")
                    print(f"回答: {pair['output']}")
            
            generated_pairs.extend(new_pairs)
            print(f"\n本次生成 {len(new_pairs)} 条新数据，累计 {len(generated_pairs)} 条")
        else:
            print("生成失败，尝试重新生成...")
        
        # 避免API调用过于频繁
        if len(generated_pairs) < total_pairs:
            print("等待 3 秒后继续生成...")
            time.sleep(3)
    
    return generated_pairs

# 生成100条数据
generated_data = generate_100_qa_pairs()

# 保存数据
with open('generated_wukong_qa_100.json', 'w', encoding='utf-8') as f:
    json.dump(generated_data, f, ensure_ascii=False, indent=2)

print(f"\n=== 生成完成 ===")
print(f"已生成 {len(generated_data)} 条数据")
print(f"数据已保存到 generated_wukong_qa_100.json")
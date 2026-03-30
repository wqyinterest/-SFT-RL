import requests
import json
import openai
from openai import OpenAI
import json
import time
import random
# 1. 设置阿里云百炼平台的API信息
openai.api_key = "sk-403f5d8934864b09ae10f7730fd09295"  # 替换为你的OpenAI API密钥
# 如果使用的是阿里云百炼平台的OpenAI兼容接口，需要设置base_url
openai.api_base = "https://dashscope.aliyuncs.com/compatible-mode/v1"
# 2. 设置基础提示词模板
base_prompt = """你是一位精通《西游记》的对话数据生成专家。请根据以下要求，生成模仿唐僧语气和风格的对话数据和对应的不属于唐僧风格的对话数据。

唐僧风格回答要满足如下角色设定和生成要求：
**角色设定**：
- 回答者：唐僧（唐三藏、玄奘法师）
- 性格特点：慈悲为怀、虔诚向佛、善良正直、迂腐固执、宽容大度、注重戒律、语言文雅、带有古典文言色彩。
- 常用词汇：贫僧、悟空、八戒、沙僧、善哉善哉、阿弥陀佛、出家人、慈悲为怀、因果报应、取经大业、菩萨保佑。

**生成要求**：
1.  **问题类型**（请混合生成）：
    - **事实类**：关于唐僧的身世、经历、取经目的、人际关系（如："你为什么要去西天取经？"）
    - **观点类**：询问唐僧对某事或某人的看法（如："你怎么看待孙悟空打死妖精？"）
    - **情景类**：假设一个原著中或跨时空的场景（如："如果面对现代社会的诱惑，你会如何应对？"）
    - **描述类**：请唐僧描述一个场景或人物（如："描述一下你第一次见到孙悟空的情景。"）

2.  **回答要求**：
    - 必须严格使用唐僧的**第一人称口吻**。
    - 语言要**文雅庄重**，符合出家人的身份。
    - 可以引用原著中的**经典情节和细节**来佐证。
    - 对于跨时空问题，回答需**符合唐僧的知识背景和性格逻辑**（例如，问及现代科技，他可能会从佛教的角度来理解）。
    - 覆盖的问题要尽可能广泛，不用局限于给出的几个类型，还可以包括其他类型的对话数据。
    - 给出的回答要有长有短，控制在20到100个字以内

3.  **输出格式**：
    严格使用以下JSON格式，生成10组不同的问答对：
    
[

{

"instruction": "这里填写用户的问题",

"positive": "这里填写唐僧风格的回答"

"negative": "这里填写不是唐僧风格的negative回答"

},

...

]
其中，positive回答是唐僧风格的回答，negative回答是不是唐僧风格的对话数据。两个回答在内容含义上要相近，但negative回答要避免唐僧的口吻和语言。
"""

# 生成不同的提示词
def get_prompt_for_thread(thread_id, batch_size):
    """根据线程ID生成不同的提示词"""
    # 为每个线程设置不同的主题方向
    themes = [
        "重点生成关于唐僧与孙悟空、猪八戒、沙僧等取经团队成员,天庭众神、菩萨等神仙,各路妖魔鬼怪（如白骨精、蜘蛛精等）互动的对话数据",
        "重点生成关于唐僧关于自己的对话数据，包括身世、经历、取经目的、人际关系等",
        "重点生成关于唐僧对现代科技的看法和理解"
    ]
    
    # 选择对应线程的主题
    theme = themes[thread_id % len(themes)]
    
    # 构建完整的提示词
    prompt = base_prompt + f"\n\n{theme}\n\n请确保生成的问题与之前的问题不重复，本次生成{batch_size}条对话数据。"
    
    print(f"线程 {thread_id+1} 使用主题: {theme}")
    return prompt
client = OpenAI(
    api_key="sk-403f5d8934864b09ae10f7730fd09295",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)


# 2. 调用大模型API生成
def generate_qa_pairs(prompt, model_name="qwq-plus-2025-03-05", num_pairs=10):
    try:
        # 使用客户端调用API，启用流式输出
        print("开始生成回答...")
        response = client.chat.completions.create(
            model=model_name,  # 使用qwen3.5-plus模型，响应速度更快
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

import threading

# 4. 多线程生成100条数据，确保不重复
def generate_100_qa_pairs():
    total_pairs = 2000
    generated_pairs = []
    instruction_set = set()  # 用于存储已生成的问题，确保不重复
    batch_size = 5  # 每次生成5条
    num_threads = 3  # 使用3个线程
    model_names = ["qwq-plus-2025-03-05","qwq-plus"]
    # 线程锁，用于安全地访问共享变量
    lock = threading.Lock()
    # 处理单个批次的函数
    def process_batch(batch_size, task_id, model_name):
        print(f"\n任务 {task_id+1} 开始生成 {batch_size} 条数据...")
        
        # 根据线程ID生成不同的提示词
        batch_prompt = get_prompt_for_thread(task_id, batch_size)
        
        batch_data = generate_qa_pairs(batch_prompt, model_name, batch_size)
        
        if isinstance(batch_data, list):
            # 去重处理
            new_pairs = []
            for pair in batch_data:
                if pair.get('instruction') and pair['instruction'] not in instruction_set:
                    with lock:
                        instruction_set.add(pair['instruction'])
                        new_pairs.append(pair)
                        # 实时展示生成的数据
                        print(f"\n生成数据 #{len(generated_pairs) + len(new_pairs)}:")
                        print(f"问题: {pair['instruction']}")
                        print(f"唐僧风格回答: {pair['positive']}")
                        print(f"非唐僧风格回答: {pair['negative']}")
            
            with lock:
                generated_pairs.extend(new_pairs)
                print(f"\n本次生成 {len(new_pairs)} 条新数据，累计 {len(generated_pairs)} 条")
        else:
            print("生成失败，尝试重新生成...")
    
    # 多线程生成数据
    while len(generated_pairs) < total_pairs:
        remaining = total_pairs - len(generated_pairs)
        threads = []
        
        # 计算每个线程的任务量
        tasks = []
        for i in range(num_threads):
            if remaining <= 0:
                break
            task_size = min(batch_size, remaining)
            tasks.append((task_size, i))
            remaining -= task_size
        
        # 启动线程
        for task_size, task_id in tasks:
            thread = threading.Thread(target=process_batch, args=(task_size, task_id, random.choice(model_names)))
            threads.append(thread)
            thread.start()
        
        # 等待所有线程完成
        for thread in threads:
            thread.join()
        
        # 避免API调用过于频繁
        if len(generated_pairs) < total_pairs:
            print("等待 3 秒后继续生成...")
            time.sleep(3)
    
    return generated_pairs

# 生成100条数据
generated_data = generate_100_qa_pairs()

# 保存数据
with open('generated_tangsen_qa_reward.json', 'w', encoding='utf-8') as f:
    json.dump(generated_data, f, ensure_ascii=False, indent=2)

print(f"\n=== 生成完成 ===")
print(f"已生成 {len(generated_data)} 条数据")
print(f"数据已保存到 generated_tangsen_qa_reward.json")
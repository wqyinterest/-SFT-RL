import os
from openai import OpenAI
import openai
# 注意: 不同地域的base_url不通用（下方示例使用北京地域的 base_url）
# - 华北2（北京）: https://dashscope.aliyuncs.com/compatible-mode/v1
# - 美国（弗吉尼亚）: https://dashscope-us.aliyuncs.com/compatible-mode/v1
# - 新加坡: https://dashscope-intl.aliyuncs.com/compatible-mode/v1
client = OpenAI(
    api_key="sk-403f5d8934864b09ae10f7730fd09295",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
completion = client.chat.completions.create(
    model="qwen3.5-plus",
    messages=[{'role': 'user', 'content': '你是谁？'}]
)

openai.api_key = "sk-403f5d8934864b09ae10f7730fd09295"  # 替换为你的OpenAI API密钥
# 如果使用的是阿里云百炼平台的OpenAI兼容接口，需要设置base_url
openai.base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"

response = openai.chat.completions.create(
            model="qwen-max",
            messages=[{"role": "user", "content": '你是谁'}],
            temperature=0.8,
            max_tokens=2000
        )
content = response.choices[0].message.content

# print(content.choices[0].message.content)
print(content)
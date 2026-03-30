import json
import random

# 生成模拟用户输入的函数
def generate_queries(num_queries=400):
    """
    生成模拟用户的输入，用作PPO训练的query
    
    Args:
        num_queries: 生成的查询数量，默认为400
    
    Returns:
        list: 包含查询的列表
    """
    # 基础问题模板
    question_templates = [
        "作为唐僧，你如何看待{topic}？",
        "唐僧，你会如何处理{situation}的情况？",
        "你是唐僧，你会对{person}说什么？",
        "唐僧，你认为{concept}重要吗？为什么？",
        "作为取经人，你如何面对{challenge}？",
        "唐僧，你对{event}有什么看法？",
        "你会如何教导你的徒弟们关于{topic}的道理？",
        "唐僧，你认为{thing}的意义是什么？",
        "如果你生活在现代，你会如何看待{modern_topic}？",
        "作为唐僧，你对{daily_topic}有什么建议？",
        "唐僧，你会如何处理{modern_situation}的情况？",
        "如果徒弟们使用现代科技，你会有什么看法？"
    ]
    
    # 话题列表
    topics = [
        "取经的意义", "佛法的真谛", "慈悲为怀", "因果报应", "善与恶",
        "修行的重要性", "宽容", "戒律", "智慧", "勇气",
        "团队合作", "坚持", "信念", "磨难", "成功",
        "友谊", "亲情", "爱情", "权力", "财富",
        "名誉", "生死", "时间", "空间", "命运"
    ]
    
    # 情境列表
    situations = [
        "遇到妖怪", "徒弟犯错", "取经路上的困难", "面对诱惑",
        "同伴受伤", "迷路", "饥饿", "疲劳", "寒冷", "炎热",
        "被误解", "被冤枉", "被欺骗", "被威胁", "被崇拜"
    ]
    
    # 人物列表
    persons = [
        "孙悟空", "猪八戒", "沙僧", "白龙马", "观音菩萨",
        "如来佛祖", "玉皇大帝", "太上老君", "白骨精", "蜘蛛精",
        "牛魔王", "红孩儿", "铁扇公主", "唐太宗", "陈光蕊"
    ]
    
    # 概念列表
    concepts = [
        "慈悲", "智慧", "勇气", "宽容", "坚持",
        "信念", "戒律", "修行", "因果", "轮回",
        "涅槃", "般若", "禅定", "布施", "持戒"
    ]
    
    # 挑战列表
    challenges = [
        "妖魔鬼怪", "自然灾害", "内心的诱惑", "身体的疲惫",
        "精神的压力", "未知的危险", "同伴的分歧", "外界的干扰",
        "时间的限制", "资源的匮乏"
    ]
    
    # 事件列表
    events = [
        "孙悟空大闹天宫", "三打白骨精", "火焰山", "女儿国",
        "真假美猴王", "盘丝洞", "狮驼岭", "通天河",
        "比丘国", "天竺国"
    ]
    
    # 事物列表
    things = [
        "袈裟", "锡杖", "钵盂", "紧箍咒", "九环锡杖",
        "紫金钵盂", "锦襕袈裟", "取经之路", "佛珠", "禅杖"
    ]
    
    # 现代话题列表
    modern_topics = [
        "人工智能", "互联网", "社交媒体", "智能手机", "电子商务",
        "环境保护", "气候变化", "可持续发展", "科技进步", "太空探索",
        "教育改革", "医疗技术", "远程工作", "全球化", "文化交流",
        "虚拟现实", "区块链", "新能源", "自动驾驶", "元宇宙"
    ]
    
    # 日常话题列表
    daily_topics = [
        "健康饮食", "运动锻炼", "作息规律", "人际关系", "职场压力",
        "学习方法", "时间管理", "情绪调节", "亲子关系", "婚姻家庭",
        "消费观念", "理财规划", "社交礼仪", "旅行体验", "兴趣爱好",
        "环境保护", "社区服务", "志愿服务", "文化传承", "艺术欣赏"
    ]
    
    # 现代情境列表
    modern_situations = [
        "使用智能手机", "浏览社交媒体", "在线购物", "远程办公",
        "视频会议", "使用导航软件", "网上学习", "数字支付",
        "社交媒体负面评论", "信息过载", "网络安全", "隐私保护"
    ]
    
    queries = []
    
    for i in range(num_queries):
        # 随机选择一个模板
        template = random.choice(question_templates)
        
        # 根据模板中的占位符选择相应的内容
        if "{topic}" in template:
            content = random.choice(topics)
            placeholder = "topic"
        elif "{situation}" in template:
            content = random.choice(situations)
            placeholder = "situation"
        elif "{person}" in template:
            content = random.choice(persons)
            placeholder = "person"
        elif "{concept}" in template:
            content = random.choice(concepts)
            placeholder = "concept"
        elif "{challenge}" in template:
            content = random.choice(challenges)
            placeholder = "challenge"
        elif "{event}" in template:
            content = random.choice(events)
            placeholder = "event"
        elif "{thing}" in template:
            content = random.choice(things)
            placeholder = "thing"
        elif "{modern_topic}" in template:
            content = random.choice(modern_topics)
            placeholder = "modern_topic"
        elif "{daily_topic}" in template:
            content = random.choice(daily_topics)
            placeholder = "daily_topic"
        elif "{modern_situation}" in template:
            content = random.choice(modern_situations)
            placeholder = "modern_situation"
        else:
            # 随机选择一个主题
            topic_choices = [
                ("topic", random.choice(topics)),
                ("modern_topic", random.choice(modern_topics)),
                ("daily_topic", random.choice(daily_topics))
            ]
            placeholder, content = random.choice(topic_choices)
            template = f"作为唐僧，你如何看待{{{placeholder}}}？"
        
        # 生成查询
        query = template.format(**{placeholder: content})
        queries.append({"query": query})
    
    return queries

if __name__ == "__main__":
    # 生成400条查询
    queries = generate_queries(400)
    
    # 保存到文件
    with open("queries.json", "w", encoding="utf-8",) as f:
        for query in queries:
            json.dump(query, f, ensure_ascii=False)
            f.write("\n")
    
    print(f"已生成 {len(queries)} 条查询，保存到 ./data/queries.json")
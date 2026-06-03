import torch
from transformers import AutoTokenizer
from model.MokioModel import MokioMindForCausalLM, MokioMindConfig

# 1. 基础配置
device = "cuda:0" if torch.cuda.is_available() else "cpu"
# 请确保这里的路径填对你刚刚跑出来的权重文件（去 out 文件夹里看叫什么名字）
weight_path = "out/pretrain_512.pth"
tokenizer_path = "model" # 指向你的分词器文件夹

# 2. 加载分词器和模型
tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
# 初始化一个空模型 (根据你的配置文件)
# 注意：这里需要传入你原本预训练时的配置字典，或者直接加载默认配置
model = MokioMindForCausalLM(MokioMindConfig())

# 3. 把你刚炼好的“灵魂”注入进去
state_dict = torch.load(weight_path, map_location=device)
model.load_state_dict(state_dict)
model = model.to(device)
model.eval() # 开启评估模式，关闭 Dropout 等训练特性

# 4. 开始文字接龙测试
print("======== 预训练模型文字接龙测试 ========")
prompt = "人工智能的未来是" # 你可以修改这里
inputs = tokenizer(prompt, return_tensors="pt").to(device)

with torch.no_grad():
    # 让模型续写 50 个 token
    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
        temperature=0.7, # 控制随机性，越低越保守
        top_k=8
    )

result = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(f"输入: {prompt}")
print(f"输出: {result}")
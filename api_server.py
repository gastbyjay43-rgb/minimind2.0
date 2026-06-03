import torch
import uvicorn
import time
from fastapi import FastAPI, Request
from transformers import AutoTokenizer
from model.MokioModel import MokioMindForCausalLM, MokioMindConfig

# 1. 基础配置
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "out/full_sft_512.pth"
TOKENIZER_PATH = "model"

app = FastAPI(title="MiniMind Bulletproof API")

# 2. 加载模型
print(f"正在加载模型至 {DEVICE}...")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
model = MokioMindForCausalLM(MokioMindConfig())
state_dict = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
model.load_state_dict(state_dict)
model.to(DEVICE).eval()
print("模型加载完成！")


# 3. 补全模型列表接口
@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{"id": "minimind-v1", "object": "model", "created": int(time.time()), "owned_by": "me"}]
    }


# 4. 终极防弹版核心接口 (直接接收原始 Request)
@app.post("/v1/chat/completions")
async def create_chat_completion(request: Request):
    # a. 强行获取所有的 JSON 数据，绝不抛出 422 错误
    data = await request.json()

    # b. 安全提取我们需要的数据 (提供默认值兜底)
    messages = data.get("messages", [])
    req_model = data.get("model", "minimind-v1")
    temperature = data.get("temperature", 0.7)
    # 如果客户端发来 null，强制转为默认值
    if temperature is None: temperature = 0.7

    # c. 构造 Prompt
    prompt = ""
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "system":
            prompt += f"<|im_start|>system\n{content}<|im_end|>\n"
        elif role == "user":
            prompt += f"<|im_start|>user\n{content}<|im_end|>\n"
        elif role == "assistant":
            prompt += f"<|im_start|>assistant\n{content}<|im_end|>\n"
    prompt += "<|im_start|>assistant\n"

    # d. 准备输入
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

    # e. 生成回答
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=True,
            temperature=temperature,
            repetition_penalty=1.2,
            eos_token_id=tokenizer.eos_token_id
        )

    # f. 解码并返回
    output_ids = outputs[0][len(inputs.input_ids[0]):]
    response_text = tokenizer.decode(output_ids, skip_special_tokens=True)

    return {
        "id": f"chatcmpl-{int(time.time())}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req_model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": response_text}, "finish_reason": "stop"}]
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
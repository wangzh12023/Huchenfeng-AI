# inference_model.py
from transformers import AutoTokenizer
from peft import PeftModel
from transformers import AutoModelForCausalLM

# =============== 模型路径 ===============
BASE_MODEL = "/home/wangzh/code-space-a6000/Huchenfeng-AI/models/Qwen2.5-7B-Instruct"
ADAPTER_PATH = "/home/wangzh/code-space-a6000/Huchenfeng-AI/qwen2.5-huchenfeng-lora/checkpoint-24500"

# =============== 加载模型 ===============
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, device_map="auto", torch_dtype="auto")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()

print("✅ 模型加载完毕，开始推理。")

# =============== 推理函数 ===============
def chat(prompt: str, max_new_tokens: int = 256):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    print("输入长度：", inputs.input_ids.shape[1])
    print("生成中，请稍候...")
    outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, temperature=0.7, do_sample=True)
    # outputs = base_model.generate(**inputs, max_new_tokens=max_new_tokens, temperature=0.7, do_sample=True)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# =============== 示例 ===============
if __name__ == "__main__":
    while True:
        text = input("你：")
        if text.lower() in ["exit", "quit"]:
            break
        reply = chat(text)
        print("户晨风：", reply)

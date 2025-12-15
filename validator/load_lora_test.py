import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

hf_cache_dir = "/media/disk/Backup/04drive/13hias/project178/cache178"
os.environ["HF_HOME"] = hf_cache_dir
os.environ["TRANSFORMERS_CACHE"] = os.path.join(hf_cache_dir, "transformers")
os.environ["HF_DATASETS_CACHE"] = os.path.join(hf_cache_dir, "datasets")
os.environ["HUGGINGFACE_HUB_CACHE"] = os.path.join(hf_cache_dir, "hub")

from lavis.models import load_model_and_preprocess
from peft.peft_model import PeftModel
from peft.config import PeftConfig
from peft import LoraConfig, get_peft_model
import torch 

def print_trainable_parameters(model):
    """
    打印模型的可训练参数数量及占比
    Args:
        model: 要统计的模型实例（如 Blip2T5）
    """
    trainable_params = 0
    all_params = 0
    
    for name, param in model.named_parameters():
        all_params += param.numel()  # 统计总参数数量
        if param.requires_grad:      # 仅统计需要梯度更新的参数（可训练）
            trainable_params += param.numel()
    
    # 计算比例并打印
    trainable_ratio = trainable_params / all_params if all_params > 0 else 0
    print(f"可训练参数: {trainable_params:,} ({trainable_ratio:.2%})")
    print(f"总参数: {all_params:,}")

device = "cuda:1"

model, vis_processors, txt_processors = load_model_and_preprocess(
    "blip2_t5",
    "pretrain_flant5xl",
    is_eval=False, 
    device=device, 
    )

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["query", "key", "value", "dense"],
    lora_dropout=0.05,
    bias="none"
)

model.Qformer = get_peft_model(model.Qformer, lora_config)
# 再加载训练好的 adapter 权重
model.Qformer.load_adapter("checkpoint_epoch_0_cosine", "default")
model.eval() 

# --- 验证测试 ---
from PIL import Image
from io import BytesIO
import requests

image_url = "https://storage.googleapis.com/sfr-vision-language-research/LAVIS/assets/merlion.png"
response = requests.get(image_url)
raw_image = Image.open(BytesIO(response.content)).convert("RGB")

image = vis_processors['eval'](raw_image).unsqueeze(0).to(device)

# 示例1-2：视觉问答（VQA）
question = "What is this landmark?"
prompt = f"Question: {question} Answer:"
text_input = txt_processors["eval"](prompt)
with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
    answer = model.generate(samples={"image": image, "text_input": text_input})

print(f"VQA Answer: {answer[0]}")
print_trainable_parameters(model)
print(model.Qformer.peft_config)
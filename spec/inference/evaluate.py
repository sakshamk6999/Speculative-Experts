import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from huggingface_hub import login
from datasets import load_dataset
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoConfig, PreTrainedModel, AutoTokenizer
from transformers import LlamaForCausalLM, Qwen2ForCausalLM
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RMSNorm
from transformers import LlamaForCausalLM, Qwen2ForCausalLM
from speculative_expert_inference import SpeculativeExperts
import time

MODEL_ID = "Qwen/Qwen2.5-3B"
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f"Running on {DEVICE}")

model_kwargs = {
    "pretrained_model_name_or_path": MODEL_ID
}

model_config = {
    'self_attention_num_key_value_heads': 4,
    'self_attention_intermediate_size': 6144,
    'cross_attention_num_key_value_heads': 4,
    'cross_attention_intermediate_size': 6144,
    'layer_self_attention_num_key_value_heads': 8,
    'layer_self_attention_intermediate_size': 3072,
    # 'variable_future_length': True , # this is to vary the length of the future prediction
    # 'staircase_mask': True,
    'tree_decoding': False,
    'verification': False,
    'depth': 7 , # (depth - 1) is the depth of the tree
    'breadth': 8,  # breadth of the tree
    'total_tokens': 62
}

model = SpeculativeExperts.from_pretrained(
    **model_kwargs,
    **model_config
).to("cuda")

model.generation_config.temperature = 1.0
model.generation_config.top_k = None
model.generation_config.top_p = 1.0
model.generation_config.repetition_penalty = None

model.eval()

trainable_parameters = sum(param.numel() for param in model.parameters() if param.requires_grad)

print("trainable_params", trainable_parameters)

tokenizer_kwargs = {
    "pretrained_model_name_or_path": MODEL_ID,
    "padding_side": "right"
}

tokenizer = AutoTokenizer.from_pretrained(**tokenizer_kwargs)

# model.generation_config.pad_token_id = tokenizer.pad_token_id = pad_token_id = int(model.lm_head.out_features) - 1
# eos_token_id = model.generation_config.eos_token_id

# assert pad_token_id not in eos_token_id
# assert len(eos_token_id) > 0

# training_dataset = {
#    "path": "HuggingFaceH4/ultrachat_200k",
#    "split": "train_sft"
# }

# validation_dataset = {
#     "path": "HuggingFaceH4/ultrachat_200k",
#     "split": "test_sft"
# }
  
# training_dataset = load_dataset(**training_dataset)
# validation_dataset = load_dataset(**validation_dataset)
# stop_token_ids = eos_token_id

# input_ids = tokenizer([training_dataset[0]['prompt']], add_special_tokens=False, ).input_ids

# model.call_to_big = 0
# torch.cuda.synchronize()
# start_time = time.time()
# print("model", model)
# # model(**tokenizer([training_dataset[0]['prompt']], add_special_tokens=False, return_tensors="pt"))

# with torch.inference_mode():
#     output_ids = model.generate(
#         torch.as_tensor(input_ids).to("cuda"),
#         do_sample=True,
#         max_new_tokens=min(512, 1976 - len(input_ids[0])),
#         pad_token_id=pad_token_id,
#         eos_token_id=eos_token_id
#     )
#     idx = model.call_to_big - 1
#     new_token = output_ids.shape[1] - len(input_ids[0])

# torch.cuda.synchronize()
# total_time = time.time() - start_time
# output_ids = output_ids[0][len(input_ids[0]):]

# # if stop_token_ids:
# #     stop_token_ids_index = [
# #         i
# #         for i, id in enumerate(output_ids)
# #         if id in stop_token_ids
# #     ]
# #     if len(stop_token_ids_index) > 0:
# #         output_ids = output_ids[: stop_token_ids_index[0]]

# output = tokenizer.decode(
#     output_ids,
#     spaces_between_special_tokens=False,
# )

# print("Output is", output)

print(f"Model Class: {type(model)}")
prompt = "The quick brown fox jumps over the lazy dog because"
input_ids = tokenizer([prompt], return_tensors="pt").input_ids.to(model.device)
print("input_ids shape", input_ids.shape)
print("--- Starting model.generate call ---")

# Use the parameter that triggers your custom _sample override
output = model.generate(
    input_ids,
    do_sample=False,             # Essential to trigger _sample
    max_new_tokens=20,          # Set a small limit for a quick check
    # You may need to pass additional **model_kwargs defined in your _sample
    # e.g., verification=True, depth=2, breadth=4 
    # verification=True, 
    num_beams=1
    # depth=2, 
    # breadth=4  # Set to False initially if your random experts might fail verification
    # ...
)

print("--- model.generate finished ---")
print(tokenizer.decode(output[0], skip_special_tokens=True))
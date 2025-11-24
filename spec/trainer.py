import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from huggingface_hub import login

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoConfig, PreTrainedModel, AutoTokenizer
from transformers import LlamaForCausalLM, Qwen2ForCausalLM
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RMSNorm
from transformers import LlamaForCausalLM, Qwen2ForCausalLM
from speculative_experts import SpeculativeExperts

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
    'variable_future_length': True , # this is to vary the length of the future prediction
    'staircase_mask': True,
}

model = SpeculativeExperts.from_pretrained(
    **model_kwargs,
    **model_config
)

for param in model.parameters():
    param.requires_grad = False

print(model)

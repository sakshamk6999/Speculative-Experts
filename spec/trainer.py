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
from speculative_experts_batch_moe import SpeculativeExperts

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
}

model = SpeculativeExperts.from_pretrained(
    **model_kwargs,
    **model_config
)

print("model is", model)

for param in model.parameters():
    param.requires_grad = False

param_groups = (model.self_attention.parameters(),
                # model.cross_attention.parameters(),
                model.layer_self_attention.parameters(),
                model.Ekv2E.parameters(),
                model.experts.parameters(),
                model.noisy_router.parameters())


for param_group in param_groups:
    for param in param_group:
        param.requires_grad = True

trainable_parameters = sum(param.numel() for param in model.parameters() if param.requires_grad)

print("trainable_params", trainable_parameters)

tokenizer_kwargs = {
    "pretrained_model_name_or_path": MODEL_ID,
    "padding_side": "right",
    "use_fast": True  
}

tokenizer = AutoTokenizer.from_pretrained(**tokenizer_kwargs)

training_dataset = {
   "path": "HuggingFaceH4/ultrachat_200k",
   "split": "train_sft"
}

validation_dataset = {
    "path": "HuggingFaceH4/ultrachat_200k",
    "split": "test_sft"
}
  
training_dataset = load_dataset(**training_dataset)
validation_dataset = load_dataset(**validation_dataset)

tokenized_input = tokenizer(training_dataset[:2]['prompt'], return_tensors='pt', padding="longest", truncation=True)


base_model_output = model.model(
    input_ids=tokenized_input['input_ids'],
    attention_mask=tokenized_input['attention_mask'],
    output_hidden_states=True
)
print("training", tokenized_input['input_ids'].shape)

print("now in the speculative decoding")

loss, stats = model(
    base_model_output=[base_model_output],
    input_ids=tokenized_input['input_ids'],
    attention_mask=tokenized_input['attention_mask'],
    response_mask=tokenized_input['attention_mask'],
    epoch=1,
    max_epochs=3)

print("loss", loss)
print("stats", stats)
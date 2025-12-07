# MIT License
#
# Copyright (c) 2024, Huawei Technologies Co., Ltd
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import logging

from datasets import load_dataset
from transformers import AutoTokenizer

from utils import setup_distributed_environment, set_seed, prepare_dataset

from speculative_moe import SpeculativeExperts

from trainer import Trainer

logger = logging.getLogger(__name__)


trainer_config = {
    "epochs": 40,
    "learning_rate": 3e-5,
    "weight_decay": 0.0,
    "warmup_steps": 50,
    "max_grad_norm": 1.0,
    "batch_size": 32,
    "zero_peak_constant": True,
    "mini_batch_size": 1
}

model_kwargs = {
    "pretrained_model_name_or_path": "Qwen/Qwen2.5-3B"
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

tokenizer_kwargs = {
    "pretrained_model_name_or_path": "Qwen/Qwen2.5-3B",
    "padding_side": "right",
    "use_fast": True  
}

training_dataset_args = {
   "path": "HuggingFaceH4/ultrachat_200k",
   "split": "train_sft[:5000]"
}

validation_dataset_args = {
    "path": "HuggingFaceH4/ultrachat_200k",
    "split": "test_sft[:500]"
}

def main():
    seed = 0

    local_rank, world_size, seed_gpu_wise, device_map = setup_distributed_environment(seed)

    set_seed(seed)

    model = SpeculativeExperts.from_pretrained(
        **model_kwargs,
        **model_config,
        device_map=device_map
    )

    # if cfg.drafter is not None:
    #     model.custom_load(cfg.drafter)

    # the Trainer detects the trainable parameters through requires_grad
    for param in model.parameters():
        param.requires_grad = False

    param_groups = (model.self_attention.parameters(),
                    model.layer_self_attention.parameters(),
                    model.Ekv2E.parameters(),
                    model.experts.parameters(),
                    model.noisy_router.parameters())
    
    for param_group in param_groups:
        for param in param_group:
            param.requires_grad = True

    tokenizer = AutoTokenizer.from_pretrained(**tokenizer_kwargs)
    assert tokenizer.padding_side == "right", "SFT/distillation works betting with padding right"
    if tokenizer.pad_token is None:
        pad_token = tokenizer.convert_ids_to_tokens(model.lm_head.out_features - 1)
        tokenizer.pad_token = pad_token
        if local_rank == 0:
            logger.warning(f"Padding token not set, setting it to {pad_token}")

    # use a different seed per GPU
    set_seed(seed_gpu_wise)

    training_dataset = load_dataset(**training_dataset_args)
    validation_dataset = load_dataset(**validation_dataset_args)
    print("model_lm_head", model.lm_head.out_features)
    print("len tokenizer", len(tokenizer))
    training_dataset = prepare_dataset(
        training_dataset,
        tokenizer,
        total_number_tokens=model.lm_head.out_features,
        rank=local_rank,
        max_length=2048
    )

    validation_dataset = prepare_dataset(
        validation_dataset,
        tokenizer,
        total_number_tokens=model.lm_head.out_features,
        rank=local_rank,
        max_length=2048
    )

    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        training_dataset=training_dataset,
        validation_dataset=validation_dataset,
        rank=local_rank,
        world_size=world_size,
        **trainer_config
    )

    trainer.train()

if __name__ == "__main__":
    main()
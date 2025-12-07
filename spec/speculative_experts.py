import os
import copy
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RMSNorm, apply_rotary_pos_emb, Qwen2RotaryEmbedding
from typing import Tuple, Union
import torch
from torch import nn
import torch.nn.functional as F
from transformers import LlamaForCausalLM, Qwen2ForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.llama.modeling_llama import LlamaRMSNorm, LlamaDecoderLayer
from cross_attention import Qwen2CrossAttention, Qwen2DecoderLayerCrossAttention

class NoisyTopkRouter(nn.Module):
    def __init__(self, n_embed, num_experts, top_k):
        super(NoisyTopkRouter, self).__init__()
        self.top_k = top_k
        #layer for router logits
        self.topkroute_linear = nn.Linear(n_embed, num_experts)
        self.noise_linear =nn.Linear(n_embed, num_experts)


    def forward(self, mh_output):
        # mh_ouput is the output tensor from multihead self attention block
        print("in the router", mh_output.shape)
        logits = self.topkroute_linear(mh_output)

        #Noise logits
        noise_logits = self.noise_linear(mh_output)

        #Adding scaled unit gaussian noise to the logits
        noise = torch.randn_like(logits)*F.softplus(noise_logits)
        noisy_logits = logits + noise

        top_k_logits, indices = noisy_logits.topk(self.top_k, dim=-1)
        zeros = torch.full_like(noisy_logits, float('-inf'))
        sparse_logits = zeros.scatter(-1, indices, top_k_logits)
        router_output = F.softmax(sparse_logits, dim=-1)

        return router_output, indices

class DraftExpert(nn.Module):
    def __init__(self,
                config,
                self_attention_num_key_value_heads,
                self_attention_intermediate_size,
                cross_attention_num_key_value_heads,
                cross_attention_intermediate_size
                ):

        super().__init__()
        config2 = copy.deepcopy(config)
        config2._attn_implementation = "sdpa"

        config2.num_key_value_heads = self_attention_num_key_value_heads
        config2.intermediate_size = self_attention_intermediate_size
        self.self_attention = Qwen2DecoderLayer(config2, 0)
        self.rotary_emb = Qwen2RotaryEmbedding(config=config2)

        config2.num_key_value_heads = cross_attention_num_key_value_heads
        config2.intermediate_size = cross_attention_intermediate_size
        self.cross_attention = Qwen2DecoderLayerCrossAttention(config2, 0)


    
    def forward(self, 
                input_embs,
                batch_size,
                seq_len,
                position_ids,
                response_mask_noisy,
                staircase_mask,
                KV,
                device,
                dtype,
                min_dtype
                ):
        print("In the draft layer")
        # Self-Attention
        seq_len_indices = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        start_positions_candidate = torch.where(
            response_mask_noisy == 0,
            seq_len_indices,
            torch.tensor(0, device=device)
        )
        start_positions, _ = torch.cummax(start_positions_candidate, dim=1)  # Shape: (batch_size, seq_len)
        print()
        print("seq_len", seq_len)
        print("response_mask", response_mask_noisy)
        idx_i = seq_len_indices.unsqueeze(2)  # Shape: (batch_size, seq_len, 1)
        idx_j = seq_len_indices.unsqueeze(1)  # Shape: (batch_size, 1, seq_len)

        start_positions_expanded = start_positions.unsqueeze(2)  # Shape: (batch_size, seq_len, 1)

        # if staircase_mask is not None and staircase_mask.any():
        #     attention_mask_sa = torch.full(
        #         (batch_size, seq_len, seq_len),
        #         fill_value=min_dtype,
        #         dtype=dtype,
        #         device=device,
        #     )

        #     mask_3d = (idx_j >= start_positions_expanded + 1) & (idx_j <= idx_i) | (idx_j == idx_i)
        #     attention_mask_sa[mask_3d] = 0.0

        #     for i in range(batch_size):
        #         if not staircase_mask[i]:
        #             attention_mask_sa[i].triu_(diagonal=1)

        #     attention_mask_sa.unsqueeze_(1)
        # else:
        attention_mask_sa = torch.full(
            (seq_len, seq_len),
            fill_value=min_dtype,
            dtype=dtype,
            device=device,
        )
        attention_mask_sa.triu_(diagonal=1)
        attention_mask_sa = attention_mask_sa[None, None]
        print("input emb shape in draft", input_embs.shape)

        (attn_output,) = self.self_attention(
            hidden_states=input_embs,
            attention_mask=attention_mask_sa,
            position_ids=position_ids,
            position_embeddings=self.rotary_emb(input_embs, position_ids),
            use_cache=False,
        )

        print("after the attn layer", attn_output.shape)

        # Cross Attention
        attention_mask_ca = torch.full(
            (batch_size, seq_len, seq_len),
            fill_value=min_dtype,
            dtype=dtype,
            device=device,
        )

        mask_3d = (idx_j <= start_positions_expanded) & (idx_j <= idx_i)
        attention_mask_ca[mask_3d] = 0.0
        attention_mask_ca.unsqueeze_(1)

        (attn_output,) = self.cross_attention(
            hidden_states=attn_output,
            hidden_states2=KV,
            attention_mask=attention_mask_ca,
            position_ids=position_ids,
            use_cache=False,
        )

        return attn_output




class SpeculativeExperts(Qwen2ForCausalLM):
    def __init__(self,
                    config,
                    layer_self_attention_num_key_value_heads,
                    layer_self_attention_intermediate_size,
                    self_attention_num_key_value_heads,
                    self_attention_intermediate_size,
                    cross_attention_num_key_value_heads,
                    cross_attention_intermediate_size,
                    variable_future_length,
                    staircase_mask=False,
                    num_experts=4
        ):

        super().__init__(config)

        #target_layer_inference is not something we are doing
        self.variable_future_length = variable_future_length
        self.staircase_mask = staircase_mask
        self.smooth_l1 = nn.SmoothL1Loss(reduction="none")

        config2 = copy.deepcopy(config)
        config2._attn_implementation = "sdpa"

        config2.hidden_size = 2 * config.num_key_value_heads * (config.hidden_size // config.num_attention_heads)
        config2.num_key_value_heads = layer_self_attention_num_key_value_heads
        config2.intermediate_size = layer_self_attention_intermediate_size
        config2.head_dim = config2.hidden_size // config2.num_attention_heads
        self.layer_self_attention = Qwen2DecoderLayer(config2, 0)
        self.rotary_emb = Qwen2RotaryEmbedding(config=config2)

        self.Ekv2E = nn.Linear(config2.hidden_size, config.hidden_size)

        self.topkrouter = NoisyTopkRouter(config.hidden_size, num_experts, 1)
        self.experts = nn.ModuleList([DraftExpert(config,
                                                  self_attention_num_key_value_heads,
                                                  self_attention_intermediate_size,
                                                  cross_attention_num_key_value_heads,
                                                  cross_attention_intermediate_size) for i in range(num_experts)])
        

    # modeling_lama forgot LlamaRMSNorm during initialization
    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, LlamaRMSNorm):
            module.weight.data.normal_(mean=0.0, std=std)
        elif isinstance(module, Qwen2RMSNorm):
            module.weight.data.normal_(mean=0.0, std=std)
    
    def forward(
            self,
            base_model_output=None,
            input_ids=None,
            attention_mask=None,
            response_mask=None,
            epoch=None,
            max_epochs=None,
            **kwargs,
        ) -> Union[Tuple, CausalLMOutputWithPast]:

        # 1. get LSA with mean

        stats = {}
        batch_size, seq_len = input_ids.shape
        device = attention_mask.device
        position_ids = attention_mask.long().cumsum(-1) - 1

        print("position_ids is", position_ids)

        # target_layer_inf_input = base_model_output[0].hidden_states[- 1 - self.target_layer_inference]
        last_hidden_state = base_model_output[0].hidden_states[-1]
        input_embs = base_model_output[0].hidden_states[0]
        nb_layers = len(base_model_output[0]['past_key_values'])
        dtype = last_hidden_state.dtype
        min_dtype = torch.finfo(dtype).min

        print("input embs shape", input_embs.shape)

        KV = torch.stack([
                torch.cat(kv, dim=-1).permute(0, 2, 1, 3).reshape(batch_size, seq_len, -1)
                for kv in base_model_output[0]['past_key_values']], 2)
        
        print("base KV shape", KV.shape)
        
        del base_model_output[0]

        # let's try without variable response length
        response_mask_noisy = response_mask
        
        response_mask = response_mask.view(-1)
        response_mask_sum = response_mask.sum() + 1e-5

        staircase_mask = None
        if self.staircase_mask:
            probability = epoch / (max_epochs / 2) if epoch < max_epochs / 2 else 1.0
            random_values = torch.rand(size=(batch_size,), device=device)
            staircase_mask = ~(random_values < probability)

            stats["staircase_mask"] = staircase_mask.float().mean()

        # Layer Self-Attention
        print("Layer Self Attention")
        KV = KV.reshape(-1, nb_layers, KV.shape[-1])
        print("KV shape in layer self attention", KV.shape)
        # position_embs = 
        print("position_ids", torch.arange(nb_layers, device=device, dtype=position_ids.dtype)[None])

        print("attention_mask shape", torch.zeros((1, 1, nb_layers, nb_layers), device=device, dtype=dtype).shape)

        # print("attention_mask", torch.zeros((1, 1, nb_layers, nb_layers), device=device, dtype=dtype))


        (KV, ) = self.layer_self_attention(
            hidden_states=KV,
            attention_mask=torch.zeros((1, 1, nb_layers, nb_layers), device=device, dtype=dtype),
            position_ids=torch.arange(nb_layers, device=device, dtype=position_ids.dtype)[None],
            position_embeddings=self.rotary_emb(KV, torch.arange(nb_layers, device=device, dtype=position_ids.dtype)[None]),
            use_cache=False,
        )
        KV = KV.mean(1).reshape(batch_size, seq_len, -1)
        KV = self.Ekv2E(KV)
        print("Embedding", KV.shape)

        # Now we will do top-K routing
        final_output = torch.zeros_like(KV)
        gating_output, indices = self.topkrouter(KV)
        print("not flattened gating output", gating_output.shape)
        flat_x = KV.view(-1, KV.size(-1))
        print("flat_x", flat_x.shape)
        flat_gating_output = gating_output.view(-1, gating_output.size(-1))
        print("flat_gating_output", flat_gating_output.shape)

        print("indices", indices.shape)

        for i, expert in enumerate(self.experts):
            # Create a mask for the inputs where the current expert is in top-k
            expert_mask = (indices == i).any(dim=-1)
            print("expert_mask view", expert_mask.shape)
            flat_mask = expert_mask.view(-1)

            print("sample mask", expert_mask[0])

            print("flat_mask", flat_mask.shape)

            if flat_mask.any():
                expert_input = flat_x[flat_mask]
                print("expert_input shape", expert_input.shape)

                print("without flatenning", KV[expert_mask].shape)

                gating_scores = flat_gating_output[flat_mask, i].unsqueeze(1)
                print(gating_scores.shape)

                expert_output = expert(expert_input,
                                    batch_size,
                                    expert_input.shape[0],
                                    position_ids,
                                    response_mask_noisy,
                                    staircase_mask,
                                    KV,
                                    device,
                                    dtype,
                                    min_dtype)
                print("expert_output", expert_output.shape)
                # Extract and apply gating scores
                
                weighted_output = expert_output * gating_scores
                
                # Update final output additively by indexing and adding
                final_output[expert_mask] += weighted_output.squeeze(1)
        

        logits = self.lm_head(final_output)
        loss = 0

        # forward KL loss
        plogq = (self.lm_head(last_hidden_state).detach().softmax(-1) * logits.log_softmax(-1)).sum(-1).view(-1)
        plogq.masked_fill_(torch.isinf(plogq), 0)

        forward_KL = - torch.sum(plogq * response_mask, -1) / response_mask_sum
        stats["forward_KL"] = forward_KL.detach()
        loss += forward_KL * 0.1

        # feature loss
        feature_loss = self.smooth_l1(final_output, last_hidden_state).mean(-1).view(-1)
        feature_loss = torch.sum(feature_loss * response_mask, -1) / response_mask_sum
        stats["feature_loss"] = feature_loss.detach()

        # additional feature loss on previous layers when target layer is set
        # if self.target_layer_inference:
        #     feature_loss = feature_loss * 0.5 + prev_feature_loss * 0.5

        loss += feature_loss

        return loss, stats


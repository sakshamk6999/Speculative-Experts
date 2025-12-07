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
from transformers.models.qwen2.modeling_qwen2 import (Qwen2Attention, Qwen2MLP, Qwen2RMSNorm, Qwen2RotaryEmbedding, 
                                                      repeat_kv, apply_rotary_pos_emb)

class NoisyTopKRouter(nn.Module):
    def __init__(self, n_embed, num_experts, top_k):
        super(NoisyTopKRouter, self).__init__()
        self.top_k = top_k
        #layer for router logits
        self.topkroute_linear = nn.Linear(n_embed, num_experts)
        self.noise_linear =nn.Linear(n_embed, num_experts)

    def forward(self, input_emb):
        logits = self.topkroute_linear(input_emb)

        #Noise logits
        noise_logits = self.noise_linear(input_emb)

        #Adding scaled unit gaussian noise to the logits
        noise = torch.randn_like(logits)*F.softplus(noise_logits)
        noisy_logits = logits + noise
        # print("Noisy logits shape", noisy_logits.shape)
        top_k_logits, indices = noisy_logits.topk(self.top_k, dim=-1)
        zeros = torch.full_like(noisy_logits, float('-inf'))
        sparse_logits = zeros.scatter(-1, indices, top_k_logits)
        router_output = F.softmax(sparse_logits, dim=-1)

        return router_output, indices



class DraftSelfAttention(Qwen2Attention):
    def __init__(self, config, layer_idx: int):
        pass


class DraftExpert(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.cross_attention = Qwen2DecoderLayerCrossAttention(config=config, layer_idx=layer_idx)

    def forward(self, input_embs, target_kv, attention_mask_ca, position_ids):
        (attn_output,) = self.cross_attention(
            hidden_states=input_embs,
            hidden_states2=target_kv,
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
                num_experts=4):
        super().__init__(config)
        self.smooth_l1 = nn.SmoothL1Loss(reduction="none")

        config2 = copy.deepcopy(config)
        config2._attn_implementation = "sdpa"

        config2.num_key_value_heads = self_attention_num_key_value_heads
        config2.intermediate_size = self_attention_intermediate_size
        self.self_attention = Qwen2DecoderLayer(config2, 0)
        self.rotary_emb_sa = Qwen2RotaryEmbedding(config=config2)

        config2.num_key_value_heads = cross_attention_num_key_value_heads
        config2.intermediate_size = cross_attention_intermediate_size
        self.experts = nn.ModuleList([DraftExpert(config2, 0) for i in range(num_experts)])

        config2.hidden_size = 2 * config.num_key_value_heads * (config.hidden_size // config.num_attention_heads)
        config2.num_key_value_heads = layer_self_attention_num_key_value_heads
        config2.intermediate_size = layer_self_attention_intermediate_size
        config2.head_dim = config2.hidden_size // config2.num_attention_heads
        self.layer_self_attention = Qwen2DecoderLayer(config2, 0)
        self.rotary_emb_lsa = Qwen2RotaryEmbedding(config=config2)

        self.Ekv2E = nn.Linear(config2.hidden_size, config.hidden_size)
        self.expert_KVs = [9, 18, 27]
        self.num_experts = 4

        # self.noisy_router = NoisyTopKRouter(config.hidden_size, num_experts, 1)
        self.noisy_router = nn.Linear(config.hidden_size, num_experts)
        
    def get_moe_loss(self, probs):
        importance = probs.mean(dim=0)                 # (E,)
        expert_ids = torch.argmax(probs, dim=-1)
        # Load: actual fraction routed
        load = torch.zeros(self.num_experts, device=probs.device)
        for e in range(self.num_experts):
            load[e] = (expert_ids == e).float().mean()
        
        #using a constant instead of hyperparam
        # aux_loss = (importance * load).sum() * self.aux_loss_weight
        aux_loss = (importance * load).sum() * 0.01
        return aux_loss
        
    def forward(
            self,
            base_model_output=None,
            input_ids=None,
            attention_mask=None,
            response_mask=None,
            **kwargs,
        ) -> Union[Tuple, CausalLMOutputWithPast]:
        loss = 0
        stats = {}
        batch_size, seq_len = input_ids.shape
        device = attention_mask.device
        position_ids = attention_mask.long().cumsum(-1) - 1

        last_hidden_state = base_model_output[0].hidden_states[-1]
        input_embs = base_model_output[0].hidden_states[0]
        nb_layers = len(base_model_output[0]['past_key_values'])
        dtype = last_hidden_state.dtype
        min_dtype = torch.finfo(dtype).min

        # print("input_embs", input_embs.shape)

        KV = torch.stack([
                torch.cat(kv, dim=-1).permute(0, 2, 1, 3).reshape(batch_size, seq_len, -1)
                for kv in base_model_output[0]['past_key_values']], 2)
        
        del base_model_output[0]

        # print("KV shappe", KV.shape)

        # Layer Self Attention

        KV = KV.reshape(-1, nb_layers, KV.shape[-1])

        # print("KV shape after reshape", KV.shape)

        (KV, ) = self.layer_self_attention(
            hidden_states=KV,
            attention_mask=torch.zeros((1, 1, nb_layers, nb_layers), device=device, dtype=dtype),
            position_ids=torch.arange(nb_layers, device=device, dtype=position_ids.dtype)[None],
            position_embeddings=self.rotary_emb_lsa(KV, torch.arange(nb_layers, device=device, dtype=position_ids.dtype)[None]),
            use_cache=False,
        )

        KV_per_experts = []

        # print("LSA KV", KV[:,:4,:].shape)

        # print("mean KV", KV.mean(1).shape)

        prev_layer = 0
        for k in self.expert_KVs:
            KV_per_experts.append(KV[:, prev_layer:k, :].mean(1))
            prev_layer = k
        KV_per_experts.append(KV[:, prev_layer:, :].mean(1))

        KV = torch.stack(KV_per_experts)

        # print("mean after each expert", KV.shape)

        del KV_per_experts
        
        KV = KV.reshape(self.num_experts, batch_size, seq_len, -1)

        KV = self.Ekv2E(KV)

        # print("embedded KV", KV.shape)


        # Self-Attention

        response_mask_noisy = response_mask
        response_mask = response_mask.view(-1)
        response_mask_sum = response_mask.sum() + 1e-5

        seq_len_indices = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        
        start_positions_candidate = torch.where(
                response_mask_noisy == 0,
                seq_len_indices,
                torch.tensor(0, device=device)
            )
        start_positions, _ = torch.cummax(start_positions_candidate, dim=1)

        idx_i = seq_len_indices.unsqueeze(2)  # Shape: (batch_size, seq_len, 1)
        idx_j = seq_len_indices.unsqueeze(1)  # Shape: (batch_size, 1, seq_len)
        
        start_positions_expanded = start_positions.unsqueeze(2)

        attention_mask_sa = torch.full(
            (seq_len, seq_len),
            fill_value=min_dtype,
            dtype=dtype,
            device=device,
        )
        attention_mask_sa.triu_(diagonal=1)
        attention_mask_sa = attention_mask_sa[None, None]

        (attn_output,) = self.self_attention(
            hidden_states=input_embs,
            attention_mask=attention_mask_sa,
            position_ids=position_ids,
            position_embeddings=self.rotary_emb_sa(input_embs, position_ids),
            use_cache=False,
        )

        # print("output shape after self attention", attn_output.shape)
        # print("mean pooled embedding", torch.mean(attn_output, dim=1).shape)
        # #prepare input for cross attention

        attention_mask_ca = torch.full(
            (batch_size, seq_len, seq_len),
            fill_value=min_dtype,
            dtype=dtype,
            device=device,
        )

        mask_3d = (idx_j <= start_positions_expanded) & (idx_j <= idx_i)
        attention_mask_ca[mask_3d] = 0.0
        attention_mask_ca.unsqueeze_(1)
        # print("attention mask for CA shape", attention_mask_ca.shape)
        #Get Noisy output

        expert_logits = self.noisy_router(torch.mean(attn_output, dim=1))       # (B, E)
        expert_probs = torch.softmax(expert_logits, dim=-1)
        expert_ids = torch.argmax(expert_logits, dim=-1)
        aux_loss = self.get_moe_loss(expert_probs)
        final_outputs = torch.zeros_like(attn_output)

        for i, expert in enumerate(self.experts):
            e_id = (i == expert_ids)
            
            if e_id.sum() == 0:
                continue
            
            # print("e_id", e_id)
            # print("LSA for this expert", KV[i][e_id].shape)
            # print("input for this expert", attn_output[e_id].shape)
            # print("atten_mask for this expert", attention_mask_ca[e_id].shape)
            # print("position id for this expert", position_ids[e_id].shape)

            expert_output = expert(attn_output[e_id], KV[i][e_id], attention_mask_ca[e_id], position_ids[e_id])

            # print("expert output", expert_output.shape)

            final_outputs[e_id] += expert_output
        
        # print("final_output", final_outputs.shape)

        logits = self.lm_head(final_outputs)
        loss = 0

        # forward KL loss
        plogq = (self.lm_head(last_hidden_state).detach().softmax(-1) * logits.log_softmax(-1)).sum(-1).view(-1)
        plogq.masked_fill_(torch.isinf(plogq), 0)

        forward_KL = - torch.sum(plogq * response_mask, -1) / response_mask_sum
        stats["forward_KL"] = forward_KL.detach()
        loss += forward_KL * 0.1

        # feature loss
        feature_loss = self.smooth_l1(attn_output, last_hidden_state).mean(-1).view(-1)
        feature_loss = torch.sum(feature_loss * response_mask, -1) / response_mask_sum
        stats["feature_loss"] = feature_loss.detach()

        loss += feature_loss
        loss += aux_loss
        
        return loss, stats
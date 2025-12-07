import os
import copy
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RMSNorm, apply_rotary_pos_emb, Qwen2RotaryEmbedding
from typing import Tuple, Union
import torch
from torch import nn
from typing import Tuple, Union, Optional, List 
import torch.nn.functional as F
from transformers.generation import GenerateEncoderDecoderOutput, GenerateDecoderOnlyOutput, validate_stopping_criteria
from transformers.generation.streamers import BaseStreamer
from transformers.generation.utils import GenerateNonBeamOutput
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers import LlamaForCausalLM, Qwen2ForCausalLM, LogitsProcessorList, StoppingCriteriaList, DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.llama.modeling_llama import LlamaRMSNorm, LlamaDecoderLayer
# from cross_attention import Qwen2CrossAttention, Qwen2DecoderLayerCrossAttention
from transformers.models.qwen2.modeling_qwen2 import (Qwen2Attention, Qwen2MLP, Qwen2RMSNorm, Qwen2RotaryEmbedding, 
                                                      repeat_kv, apply_rotary_pos_emb)
from inference_cross_attention import Qwen2DecoderLayerCrossAttention
from tree_attention import Qwen2ModelTreeAttentionMask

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

    def forward(self, input_embs, target_kv, position_ids):
        (attn_output,) = self.cross_attention(
            hidden_states=input_embs,
            hidden_states2=target_kv,
            position_ids=position_ids,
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
                tree_decoding,
                verification,
                depth,
                breadth,
                total_tokens,
                num_experts=4
        ):

        super().__init__(config)
        self.call_to_big = 0

        config2 = copy.deepcopy(config)
        config2._attn_implementation = "sdpa"

        config2.num_key_value_heads = self_attention_num_key_value_heads
        config2.intermediate_size = self_attention_intermediate_size
        self.self_attention = Qwen2DecoderLayer(config2, 0)
        # self.rotary_emb_sa = Qwen2RotaryEmbedding(config=config2)

        config2.num_key_value_heads = cross_attention_num_key_value_heads
        config2.intermediate_size = cross_attention_intermediate_size
        self.experts = nn.ModuleList([DraftExpert(config2, 0) for i in range(num_experts)])

        config2.hidden_size = 2 * config.num_key_value_heads * (config.hidden_size // config.num_attention_heads)
        config2.num_key_value_heads = layer_self_attention_num_key_value_heads
        config2.intermediate_size = layer_self_attention_intermediate_size
        config2.head_dim = config2.hidden_size // config2.num_attention_heads
        self.layer_self_attention = Qwen2DecoderLayer(config2, 0)
        # self.rotary_emb_lsa = Qwen2RotaryEmbedding(config=config2)

        self.Ekv2E = nn.Linear(config2.hidden_size, config.hidden_size)
        self.expert_KVs = [9, 18, 27]
        self.num_experts = 4

        # Need to make the custom load method
        # self.noisy_router = NoisyTopKRouter(config.hidden_size, num_experts, 1)
        self.noisy_router = nn.Linear(config.hidden_size, num_experts)
        

        if not isinstance(self.model, Qwen2ModelTreeAttentionMask):
            self.model.__class__ = Qwen2ModelTreeAttentionMask

        self.stats = []
        self.tree_decoding = tree_decoding
        self.verification = verification
        self.depth = depth
        self.breadth = breadth
        self.total_tokens = total_tokens
        self.call_to_big += 1
        assert self.dtype == next(self.parameters()).dtype
        self.min_dtype = torch.finfo(self.dtype).min

        if self.depth == 1 and self.verification:
            self.verification = False

        if self.tree_decoding:
            assert self.verification

            init_tree_mask = torch.full(
                (breadth, breadth),
                fill_value=self.min_dtype,
                dtype=self.dtype,
            )
            init_tree_mask.fill_diagonal_(0)
            self.init_tree_mask = init_tree_mask[None, None]
        else:
            self.breadth = 1

        
    def __del__(self):
        if len(self.stats) > 0:
            m_value = max(self.stats)
            prob = np.histogram(self.stats, bins=np.arange(1, m_value + 2), density=True)
            print(f"{np.histogram(self.stats, bins=np.arange(1, m_value + 2))}")
            print(f"{prob}")
            print(f"avg len: {prob[0] @ np.arange(1, m_value + 2)[:prob[0].shape[0]]}")
    
    def custom_load(self, load_path, dtype):
        state_dict = {}
        if os.path.exists(os.path.join(load_path, "model.safetensors")):
            with safe_open(os.path.join(load_path, "model.safetensors"), framework="pt", device=self.device.type) as f:
                for k in f.keys():
                    state_dict[k] = f.get_tensor(k).to(dtype=dtype)
        else:
            raise()

        if state_dict == {}:
            print("WARNING : failed to load previous LLM state")
        else:
            print(f"LOADING successfully {load_path} states ({len(state_dict)} numbers of keys)")
        incompatible_keys = self.load_state_dict(state_dict, strict=False)
        assert len(incompatible_keys.unexpected_keys) == 0
        
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        last_hidden_state=None,
        response_masks=None,
        recall_big=False,
        past_key_values2=None,
        tree_masks=None,
        gen_step=None,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        
        batch_size, seq_len = input_ids.shape

        if last_hidden_state is None:
            self.call_to_big += 1
            with torch.no_grad():
                base_model_output = super().forward(input_ids=input_ids, attention_mask=attention_mask,
                                                    position_ids=position_ids,
                                                    past_key_values=past_key_values, inputs_embeds=inputs_embeds,
                                                    labels=labels,
                                                    use_cache=True, output_attentions=output_attentions,
                                                    output_hidden_states=True, return_dict=return_dict,
                                                    cache_position=cache_position, **kwargs)
            
            nb_layers = len(base_model_output['past_key_values'])
            last_hidden_state = base_model_output.hidden_states[-1]
            

            # print("nb_layers", nb_layers)
            # print("past_key_values", base_model_output.keys())

            KV = torch.stack([
                    torch.cat(kv, dim=-1).permute(0, 2, 1, 3).reshape(batch_size, seq_len, -1)
                    for kv in base_model_output['past_key_values']], 2)
            

            # Layer Self Attention

            KV = KV.reshape(-1, nb_layers, KV.shape[-1])

            # print("KV shape after reshape", KV.shape)

            (KV, ) = self.layer_self_attention(
                hidden_states=KV,
                attention_mask=torch.zeros((1, 1, nb_layers, nb_layers), device=self.device, dtype=self.dtype),
                position_ids=torch.arange(nb_layers, device=self.device, dtype=position_ids.dtype)[None],
                # position_embeddings=self.rotary_emb_lsa(KV, torch.arange(nb_layers, device=self.device, dtype=position_ids.dtype)[None]),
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

            print("embedded KV", KV.shape)

            # Cross Attention caching KV inputs
            cache_KV = []
            for k, expert in enumerate(self.experts):
                cache_KV.append(expert.cross_attention.process_kv(KV[k], 0))
                print("KV shape before", KV[k].shape)
                print("KV after expert process_KV", expert.cross_attention.process_kv(KV[k], 0)[0].shape)

            past_key_values2 = DynamicCache()
            last_hidden_state = last_hidden_state[:, -1:]
            base_model_output["hidden_states"] = cache_KV

            logits = self.lm_head(last_hidden_state)

            base_model_output["logits"] = logits
            base_model_output["past_key_values2"] = past_key_values2
            return base_model_output
        
        # lm_head
        if recall_big:
            prev_KV = last_hidden_state
            self.call_to_big += 1
            with torch.no_grad():
                base_model_output = super().forward(input_ids=input_ids, attention_mask=attention_mask,
                                                    position_ids=position_ids,
                                                    past_key_values=past_key_values, inputs_embeds=inputs_embeds,
                                                    labels=labels,
                                                    use_cache=True, output_attentions=output_attentions,
                                                    output_hidden_states=True, return_dict=return_dict,
                                                    cache_position=cache_position, **kwargs)

                last_hidden_state = base_model_output.hidden_states[-1]

            base_model_output["hidden_states"] = prev_KV
            base_model_output["past_key_values2"] = past_key_values2
            logits = self.lm_head(last_hidden_state)
            base_model_output["logits"] = logits

            return base_model_output
        
        KV = last_hidden_state
        print("KV", len(KV), "shape of K", KV[0][0].shape)
        print("input_ids shape", input_ids.shape)
        base_model_output = {"hidden_states": KV}
        position_ids2 = cache_position[None]
        print("position_ids2", position_ids2)

        first_call = False
        if past_key_values2.get_seq_length() == 0:
            input_embs = self.model.embed_tokens(input_ids)
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device)[None]
            first_call = True

            tree_masks = torch.full(
                (input_embs.shape[1], input_embs.shape[1]),
                fill_value=self.min_dtype,
                dtype=self.dtype,
                device=self.device,
            )
            tree_masks = torch.triu(tree_masks, diagonal=1)[None, None]
        elif gen_step == 1:
            input_embs = self.model.embed_tokens(input_ids)
            position_ids = position_ids2 - torch.arange(input_ids.shape[1] - 1, -1, -1, device=input_ids.device)
            first_call = True

            tree_masks = torch.full(
                (past_key_values2.get_seq_length() + input_embs.shape[1],
                    past_key_values2.get_seq_length() + input_embs.shape[1]),
                fill_value=self.min_dtype,
                dtype=self.dtype,
                device=self.device,
            )
            tree_masks = torch.triu(tree_masks, diagonal=1)[None, None, past_key_values2.get_seq_length():]
        else:
            input_embs = self.model.embed_tokens(input_ids[:, -self.breadth:])

        # sample 
        # sample_output = self.self_attention(
        #     hidden_states=input_embs,
        #     position_ids=position_ids2 if not first_call else position_ids,
        #     attention_mask=tree_masks,
        #     use_cache=True,
        #     past_key_value=past_key_values2,
        #     position_embeddings=self.rotary_emb_sa(input_embs, position_ids2 if not first_call else position_ids)
        # )

        print("input_embs output", input_embs.shape)
        # print("sample output", sample_output)
        # print("past key value", past_key_values2)
        # Self-Attention
        (attn_output, past_key_values2) = self.self_attention(
            hidden_states=input_embs,
            position_ids=position_ids2 if not first_call else position_ids,
            attention_mask=tree_masks,
            use_cache=True,
            past_key_value=past_key_values2
        )

        print("output shape after self attention", attn_output.shape)
        # print("mean pooled embedding", torch.mean(attn_output, dim=1).shape)
        ## need to look into this
        if first_call:
            attn_output = attn_output[:, -1:]
            # position_ids2 = position_ids2[:,-1:]
        print("output shape after first call attention", attn_output.shape)
        # # Cross Attention
        # (attn_output,) = self.cross_attention(
        #     hidden_states=attn_output,
        #     hidden_states2=KV,
        #     position_ids=position_ids2,
        # )

        #Get Noisy output

        expert_logits = self.noisy_router(torch.mean(attn_output, dim=1))       # (B, E)
        expert_probs = torch.softmax(expert_logits, dim=-1)
        expert_ids = torch.argmax(expert_logits, dim=-1)
        final_outputs = torch.zeros_like(attn_output)

        for i, expert in enumerate(self.experts):
            e_id = (i == expert_ids)
            
            if e_id.sum() == 0:
                continue
            
            print("e_id", e_id)
            print("LSA for this expert", KV[i][0][e_id].shape)
            print("input for this expert", attn_output[e_id].shape)
            print("position id for this expert", position_ids2[e_id].shape)

            expert_output = expert(attn_output[e_id], [KV[i][0][e_id], KV[i][1][e_id]], position_ids2[e_id])

            # print("expert output", expert_output.shape)

            final_outputs[e_id] += expert_output
        
        # print("final_output", final_outputs.shape)


        logits = self.lm_head(final_outputs)
        base_model_output["logits"] = logits
        base_model_output["small_model_features"] = final_outputs
        base_model_output["last_hidden_state"] = last_hidden_state
        base_model_output["next_pred_feat"] = final_outputs
        base_model_output["past_key_values2"] = past_key_values2

        return base_model_output


    
    @torch.inference_mode()
    def _sample(
            self,
            input_ids: torch.LongTensor,
            logits_processor: Optional[LogitsProcessorList] = None,
            stopping_criteria: Optional[StoppingCriteriaList] = None,
            max_length: Optional[int] = None,
            pad_token_id: Optional[int] = None,
            eos_token_id: Optional[Union[int, List[int]]] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            output_scores: Optional[bool] = None,
            output_logits: Optional[bool] = None,
            return_dict_in_generate: Optional[bool] = None,
            synced_gpus: bool = False,
            streamer: Optional["BaseStreamer"] = None,
            **model_kwargs,
    ) -> Union[GenerateNonBeamOutput, torch.LongTensor]:
        # print("in our sampling technique")
        logits_processor = logits_processor if logits_processor is not None else LogitsProcessorList()
        stopping_criteria = stopping_criteria if stopping_criteria is not None else StoppingCriteriaList()

        if max_length is not None:
            warnings.warn(
                "`max_length` is deprecated in this function, use"
                " `stopping_criteria=StoppingCriteriaList([MaxLengthCriteria(max_length=max_length)])` instead.",
                UserWarning,
            )
            stopping_criteria = validate_stopping_criteria(stopping_criteria, max_length)
        assert len(stopping_criteria) == 2  # max length and EosToken

        output_scores = output_scores if output_scores is not None else self.generation_config.output_scores
        output_attentions = (
            output_attentions if output_attentions is not None else self.generation_config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.generation_config.output_hidden_states
        )
        return_dict_in_generate = (
            return_dict_in_generate
            if return_dict_in_generate is not None
            else self.generation_config.return_dict_in_generate
        )

        # init attention / hidden states / scores tuples
        raw_logits = () if (return_dict_in_generate and output_logits) else None
        scores = () if (return_dict_in_generate and output_scores) else None
        decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
        cross_attentions = () if (return_dict_in_generate and output_attentions) else None
        decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

        # if model is an encoder-decoder, retrieve encoder attention weights and hidden states
        if return_dict_in_generate and self.config.is_encoder_decoder:
            encoder_attentions = model_kwargs["encoder_outputs"].get("attentions") if output_attentions else None
            encoder_hidden_states = (
                model_kwargs["encoder_outputs"].get("hidden_states") if output_hidden_states else None
            )

        # keep track of which sequences are already finished
        batch_size, cur_len = input_ids.shape
        if "inputs_embeds" in model_kwargs:
            cur_len = model_kwargs["inputs_embeds"].shape[1]
        this_peer_finished = False
        unfinished_sequences = torch.ones(batch_size, dtype=torch.long, device=input_ids.device)
        model_kwargs["cache_position"] = torch.arange(cur_len, device=input_ids.device)
        last_hidden_state = None
        past_key_values = model_kwargs.get("past_key_values", None)
        past_key_values2 = None
        averaged_accepted_len = []
        gen_step = 0
        tree_masks = None
        tree_tok_scores = []
        tree_tok = []
        parents_list = []
        one_zero = torch.zeros_like(input_ids[0:1, 0:1])

        while self._has_unfinished_sequences(this_peer_finished, synced_gpus, device=input_ids.device):
            # prepare model inputs
            model_inputs = dict(past_key_values=past_key_values)

            if past_key_values2 is not None and past_key_values2.get_seq_length() > 0 and gen_step >= 1:
                model_inputs["input_ids"] = input_ids[:, past_key_values2[0][0].shape[2]:]
            else:
                model_inputs["input_ids"] = input_ids

            if gen_step == self.depth and last_hidden_state is not None:
                # correct cache_position
                # print("In the gen_Step", gen_step, "keys", model_inputs.keys())
                if self.tree_decoding:
                    valid_tokens = model_inputs['past_key_values'][0][0].shape[2]

                    scores_list = torch.cat(tree_tok_scores, dim=0).view(-1)
                    ss_token_list = torch.cat(tree_tok, dim=0).view(-1)
                    total_tokens = min(self.total_tokens, scores_list.shape[0])
                    top_scores = torch.topk(scores_list, total_tokens, dim=-1)
                    top_scores_index = top_scores.indices
                    top_scores_index = torch.sort(top_scores_index).values

                    draft_tokens = ss_token_list[top_scores_index]
                    draft_tokens = torch.cat((input_ids[0, valid_tokens:valid_tokens + 1], draft_tokens), dim=0)
                    model_inputs['input_ids'] = draft_tokens[None]

                    draft_parents = torch.cat(parents_list, dim=0)[top_scores_index // self.breadth].long()
                    mask_index = torch.searchsorted(top_scores_index, draft_parents - 1, right=False)
                    mask_index[draft_parents == 0] = -1
                    mask_index = mask_index + 1

                    tree_mask = torch.full(
                        (total_tokens + 1, total_tokens + 1),
                        fill_value=self.min_dtype,
                        dtype=tree_masks.dtype,
                        device=mask_index.device,
                    )

                    tree_mask2 = torch.eye(total_tokens + 1, device=mask_index.device).bool()
                    tree_mask2[:, 0] = True
                    for i in range(total_tokens):
                        tree_mask2[i + 1].add_(tree_mask2[mask_index[i]])
                    tree_mask[tree_mask2] = 0.0

                    tree_position_ids = torch.sum(tree_mask2, dim=1) - 1
                    model_inputs['position_ids'] = (valid_tokens + tree_position_ids)[None]
                    model_inputs['cache_position'] = model_inputs['position_ids'][0]

                    see_all_valid = torch.zeros((tree_mask.shape[0], valid_tokens), dtype=tree_mask.dtype,
                                                device=tree_mask.device)
                    tree_mask = torch.cat((see_all_valid, tree_mask), -1)
                    model_inputs['attention_mask'] = tree_mask[None, None]
                else:
                    model_inputs['cache_position'] = model_inputs['cache_position'] + torch.arange(
                        model_inputs['input_ids'].shape[1], device=model_inputs['cache_position'].device) - \
                                                        model_inputs['input_ids'].shape[1] + 1

                tree_tok_scores = []
                tree_tok = []
                parents_list = []
            else:
                model_inputs['attention_mask'] = torch.ones_like(model_inputs['input_ids'])
                model_inputs['position_ids'] = model_inputs['attention_mask'].long().cumsum(-1) - 1
                model_inputs['cache_position'] = model_kwargs['cache_position']

            # forward pass to get next token
            # print("For genstep", gen_step, "cache position", model_inputs.keys(), "model_kwards position", model_kwargs['cache_position'])
            outputs = self(
                **model_inputs,
                return_dict=True,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                last_hidden_state=last_hidden_state,
                recall_big=gen_step == self.depth and last_hidden_state is not None,
                past_key_values2=past_key_values2,
                tree_masks=tree_masks,
                gen_step=gen_step
            )

            # print("In the sample got token", outputs)

            if gen_step == self.depth or last_hidden_state is None:
                if last_hidden_state is not None and self.verification:
                    nb_layers = len(outputs["past_key_values"])
                    
                    ### Removed the check for Tree Decoding
                    if self.tree_decoding:
                        noleaf_index = torch.unique(mask_index).tolist()
                        noleaf_num = len(noleaf_index) - 1
                        leaf_num = total_tokens - noleaf_num
                        max_depth = torch.max(tree_position_ids) + 1
                        retrieve_indices = torch.zeros(leaf_num, max_depth.item(), dtype=torch.long) - 1

                        position_ids_list = tree_position_ids.tolist()
                        mask_index_list = mask_index.tolist()

                        rid = 0
                        for i in range(total_tokens + 1):
                            if i not in noleaf_index:
                                cid = i
                                depth = position_ids_list[i]
                                for j in reversed(range(depth + 1)):
                                    retrieve_indices[rid][j] = cid
                                    cid = mask_index_list[cid - 1]
                                rid += 1

                        posterior = outputs["logits"][0, retrieve_indices]
                        candidates = torch.cat((model_inputs["input_ids"], one_zero), -1)[0, retrieve_indices]
                        posterior_mask = (
                                candidates[:, 1:] == torch.argmax(posterior[:, :-1], dim=-1)
                        ).int()
                        candidates_accept_length = (torch.cumprod(posterior_mask, dim=1)).sum(dim=1)
                        accept_length = candidates_accept_length.max()

                        # Choose the best candidate
                        if accept_length == 0:
                            # Default to the first candidate if none are accepted
                            best_candidate = torch.tensor(0, dtype=torch.long, device=candidates.device)
                        else:
                            best_candidate = torch.argmax(candidates_accept_length).to(torch.long)

                        input_ids = input_ids[:, :valid_tokens]
                        input_ids = torch.cat(
                            [input_ids, candidates[None, best_candidate, : accept_length + 1].to(input_ids.device)],
                            dim=-1
                        )

                        #  check stopping criterion:
                        for i in range(accept_length.item()):
                            unfinished_sequences = unfinished_sequences & ~stopping_criteria(
                                input_ids[:, :valid_tokens + i + 2], None)
                            this_peer_finished = unfinished_sequences.max() == 0
                            if this_peer_finished:
                                input_ids = input_ids[:, :valid_tokens + i + 2]
                                break
                        if this_peer_finished:
                            averaged_accepted_len.append(input_ids.shape[1] - valid_tokens)
                            break

                        averaged_accepted_len.append(accept_length.item() + 1)

                        select_indices = (
                                retrieve_indices[best_candidate, : accept_length + 1] + valid_tokens
                        )
                        for i in range(nb_layers):
                            for k in range(2):
                                layer_cache = outputs['past_key_values'][i]
                                tgt = layer_cache[k][..., select_indices, :]
                                dst = layer_cache[k][..., valid_tokens: valid_tokens + tgt.shape[-2], :]
                                dst.copy_(tgt, non_blocking=True)

                        outputs["logits"] = posterior[best_candidate, accept_length][None, None]
                    else:
                        verifier = model_inputs["input_ids"][0, 1:] == outputs["logits"][0, :-1].argmax(-1)
                        nb_verified_tokens = 1 + torch.cat(
                            (verifier, torch.zeros_like(verifier[0:1]))
                        ).int().argmin().item()
                        tot_verified_tokens = (input_ids.shape[1] - model_inputs["input_ids"].shape[1]
                                                + nb_verified_tokens)

                        # check stopping criterion:
                        for i in range(input_ids.shape[1] - model_inputs["input_ids"].shape[1] + 1,
                                        tot_verified_tokens):
                            unfinished_sequences = unfinished_sequences & ~stopping_criteria(input_ids[:, :i + 1], None)
                            this_peer_finished = unfinished_sequences.max() == 0
                            if this_peer_finished:
                                input_ids = input_ids[:, :i + 1]
                        if this_peer_finished:
                            break

                        input_ids = input_ids[:, :tot_verified_tokens]
                        averaged_accepted_len.append(nb_verified_tokens)

                        outputs["logits"] = outputs["logits"][:, :nb_verified_tokens]


                    outputs["past_key_values"].crop(input_ids.shape[-1])
                    outputs["past_key_values2"].crop(valid_tokens + 1)

                    shapes = outputs["past_key_values"][0][0].shape
                    seq_len = outputs["hidden_states"][0].shape[2]
                    KV = torch.stack(
                        [torch.cat(kv, dim=-1)[:, :, seq_len:].permute(
                            0, 2, 1, 3
                        ).reshape(shapes[0], shapes[2] - seq_len, -1)
                            for kv in outputs['past_key_values']], 2)
                    KV = KV.reshape(-1, nb_layers, KV.shape[-1])

                    # print("# in the decoding step layer_self_attention", KV.shape)

                    (KV,) = self.layer_self_attention(
                        hidden_states=KV,
                        attention_mask=torch.zeros((1, 1, nb_layers, nb_layers), device=self.device, dtype=self.dtype),
                        position_ids=torch.arange(nb_layers, device=KV.device, dtype=torch.long)[None],
                        use_cache=False,
                    )
                    KV = KV.mean(1).reshape(shapes[0], shapes[2] - seq_len, -1)

                    print("after kv mean", KV.shape)

                    KV = self.Ekv2E(KV)
                    key_states, value_states = self.cross_attention.process_kv(KV, seq_len)

                    # outputs["hidden_states"] = [torch.cat((outputs["hidden_states"][0], key_states), 2),
                    #                             torch.cat((outputs["hidden_states"][1], value_states), 2)]

                    ##############
                    cache_KV = []
                    for k, expert in enumerate(self.experts):
                        key_states, value_states = expert.cross_attention.process_kv(KV[k], 0)
                        
                        K_cache_prev = outputs["hidden_states"][k][0]
                        V_cache_prev = outputs['hidden_states'][k][1]

                        cache_KV.append([torch.cat((K_cache_prev, key_states), 2), torch.cat((V_cache_prev, value_states), 2)])

                    outputs["hidden_states"] = cache_KV

                    ##############

                    model_kwargs['attention_mask'] = model_kwargs['attention_mask'][:, :input_ids.shape[1]]
                    model_kwargs['cache_position'][-1:] = input_ids.shape[1] - 1

                past_key_values = outputs["past_key_values"]
                gen_step = 0

            last_hidden_state = outputs["hidden_states"]
            past_key_values2 = outputs["past_key_values2"]
            # print("in the sample, past_key_value", past_key_values2.get_seq_length())
            if synced_gpus and this_peer_finished:
                continue  # don't waste resources running the code we don't need

            ## Removed the tree decoding step
            
            if self.tree_decoding:
                if gen_step == 0:
                    next_token_logits = outputs["logits"][:, -1, :].log_softmax(-1)
                else:
                    next_token_logits = outputs["logits"].log_softmax(-1)
            else:
                next_token_logits = outputs["logits"][:, -1, :]

            # pre-process distribution
            next_tokens_scores = logits_processor(input_ids, next_token_logits)

            # Store scores, attentions and hidden_states when required
            if return_dict_in_generate:
                if output_scores:
                    scores += (next_tokens_scores,)
                if output_logits:
                    raw_logits += (next_token_logits,)
                if output_attentions:
                    decoder_attentions += (
                        (outputs.decoder_attentions,) if self.config.is_encoder_decoder else (outputs.attentions,)
                    )
                    if self.config.is_encoder_decoder:
                        cross_attentions += (outputs.cross_attentions,)

                if output_hidden_states:
                    decoder_hidden_states += (
                        (outputs.decoder_hidden_states,)
                        if self.config.is_encoder_decoder
                        else (outputs.hidden_states,)
                    )

            # argmax
            ## Removed the Tree Decoding
            if self.tree_decoding:
                if gen_step == 0:
                    next_tokens = torch.argmax(next_tokens_scores, dim=-1)
                    tree_masks = torch.zeros(
                        size=(1, 1, 1, input_ids.shape[1] + 1),
                        dtype=self.dtype,
                        device=input_ids.device
                    )
                elif gen_step == 1:
                    topk_ind_val = torch.topk(next_tokens_scores.view(-1), self.breadth, dim=-1)
                    next_tokens, topk_cs_p = topk_ind_val.indices, topk_ind_val.values
                    tree_masks = torch.cat((tree_masks.repeat(1, 1, self.breadth, 1), self.init_tree_mask.to(tree_masks.device)), dim=3)

                    tree_tok_scores.append(topk_cs_p[None])
                    tree_tok.append(next_tokens[None])
                    parents_list.append(torch.zeros(1, dtype=torch.long, device=topk_cs_p.device))
                    topk_cs_index = torch.arange(self.breadth, device=topk_cs_p.device)
                else:
                    ii = (gen_step - 2)
                    bias1 = self.breadth if ii > 0 else 0
                    bias2 = max(0, ii - 1)
                    bias = 1 + self.breadth ** 2 * bias2 + bias1
                    parents = (topk_cs_index + bias)
                    parents_list.append(parents)

                    topk_ind_val2 = torch.topk(next_tokens_scores, self.breadth, dim=-1)
                    next_tokens2, topk_cs_p2 = topk_ind_val2.indices, topk_ind_val2.values

                    cu_scores = topk_cs_p2 + topk_cs_p[:, None]

                    topk_cs = torch.topk(cu_scores.view(-1), self.breadth, dim=-1)
                    topk_cs_index, topk_cs_p = topk_cs.indices, topk_cs.values

                    out_ids = topk_cs_index // self.breadth
                    next_tokens = next_tokens2.view(-1)[topk_cs_index]

                    tree_masks = torch.cat((tree_masks[:, :, out_ids], self.init_tree_mask), dim=3)

                    tree_tok_scores.append(cu_scores[0])
                    tree_tok.append(next_tokens2[0])
            else:
                next_tokens = torch.argmax(next_tokens_scores, dim=-1)


            # update generated ids, model inputs, and length for next step
            input_ids = torch.cat([input_ids, next_tokens[None, :]], dim=-1)
            if streamer is not None:
                streamer.put(next_tokens.cpu())
            model_kwargs = self._update_model_kwargs_for_generation(
                outputs,
                model_kwargs,
                is_encoder_decoder=self.config.is_encoder_decoder,
            )

            # if eos_token was found in one sentence, set sentence to finished
            if not self.verification or gen_step == 0:
                unfinished_sequences = unfinished_sequences & ~stopping_criteria(input_ids, scores)
                this_peer_finished = unfinished_sequences.max() == 0

            gen_step += 1
            # print(f"GenStep {gen_step - 1} completed")

        if streamer is not None:
            streamer.end()

        if self.verification:
            self.stats.extend(averaged_accepted_len)

        if return_dict_in_generate:
            if self.config.is_encoder_decoder:
                return GenerateEncoderDecoderOutput(
                    sequences=input_ids,
                    scores=scores,
                    logits=raw_logits,
                    encoder_attentions=encoder_attentions,
                    encoder_hidden_states=encoder_hidden_states,
                    decoder_attentions=decoder_attentions,
                    cross_attentions=cross_attentions,
                    decoder_hidden_states=decoder_hidden_states,
                    past_key_values=model_kwargs.get("past_key_values"),
                )
            else:
                return GenerateDecoderOnlyOutput(
                    sequences=input_ids,
                    scores=scores,
                    logits=raw_logits,
                    attentions=decoder_attentions,
                    hidden_states=decoder_hidden_states,
                    past_key_values=model_kwargs.get("past_key_values"),
                )
        else:
            return input_ids       
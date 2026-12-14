"""ABC: Attention Balancing and Cross-Modal Correction for VideoLLaMA2-AV.

Training-free decoding with two components:

* IAB (Inter-Modality Attention Balancing)
    In layers [layer_start, layer_end) the visual keys are shifted towards the
    audio keys:  K_V' = K_V + gamma * (mean(K_A) - mean(K_V))   (Eq. 5-6).
    The shift vector is computed once from the audio-visual branch and reused
    for the video-only branch.

* SCMC (Selective Cross-Modal Correction)
    Four branches are decoded in lockstep: audio-visual (va), video-only (v),
    audio-only (a) and text-only (q). For each modality M in {a, v}:
        suppress  D_M^- = max(logit_va - logit_M, 0)   (non-target influence, Eq. 4, 8)
        restore   D_M^+ = max(logit_M  - logit_q, 0)   (target evidence, Eq. 3, 7)
        gate      r_M   = sigmoid(k * (margin(logit_M) - tau))   (Eq. 9-10)
        weight    w_M   = modality relevance from the modality query prompt
        logit     = logit_va + sum_M w_M * r_M * (res_M * D_M^+ - sup_M * D_M^-)   (Eq. 11-12)

Equation numbers refer to the paper.

Requires the official VideoLLaMA2 (audio_visual branch) on the Python path;
see setup.sh.
"""

import copy

import torch
from videollama2.constants import DEFAULT_AUDIO_TOKEN, DEFAULT_VIDEO_TOKEN
from videollama2.mm_utils import tokenizer_multimodal_token

# Number of tokens VideoLLaMA2.1-7B-AV produces for one video / one audio clip.
NUM_VIDEO_TOKENS = 676
NUM_AUDIO_TOKENS = 1496

LLAMA_SYSTEM_PROMPT = (
    "<<SYS>>\nYou are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe. "
    "Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. "
    "Please ensure that your responses are socially unbiased and positive in nature.\n"
    "If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. "
    "If you don't know the answer to a question, please don't share false information.\n<</SYS>>"
)


def _past_to(past_key_values, device):
    """Move a KV cache to `device` (the cache of idle branches is kept on CPU)."""
    result = []
    for layer_past in past_key_values:
        if isinstance(layer_past, (tuple, list)):
            result.append(tuple(
                kv.to(device, non_blocking=True) if isinstance(kv, torch.Tensor) else kv
                for kv in layer_past
            ))
        elif isinstance(layer_past, torch.Tensor):
            result.append(layer_past.to(device, non_blocking=True))
        else:
            result.append(layer_past)
    return tuple(result)


def _confidence_margin(logits, k=2):
    """Prediction margin z_M = l_M^[1] - l_M^[2] of a branch (Eq. 9)."""
    top2 = torch.topk(logits, k).values
    return (top2[0] - top2[1]).item()


def abc_decode(
    image_or_videos, instruct, model, tokenizer,
    modals=('video', 'video', 'audio', 'text'),
    add_prompt='',
    max_new_tokens=256,
    # ---------------- IAB ----------------
    layer_start=23, layer_end=28,
    gamma=2.0,
    iab_in_weight_pass=True,
    # ---------------- SCMC gate ----------------
    tau_a=2.0, k_gate_a=1.0,
    tau_v=2.0, k_gate_v=1.0,
    # ---------------- SCMC correction strength ----------------
    alpha_sup_a=1.0, alpha_res_a=0.75,
    beta_sup_v=1.0, beta_res_v=0.2,
    return_weights=False,
    debug=False,
):
    """Generate an answer with ABC.

    Args:
        image_or_videos: [tensor_va, tensor_v, tensor_a, None]. tensor_va is a
            dict {'video': ..., 'audio': ...}; tensor_v / tensor_a are the
            video-only and audio-only inputs.
        instruct: the user question (str).
        add_prompt: modality query prompt X_m used to estimate (w_a, w_v).
        layer_start, layer_end: IAB is applied to layers [layer_start, layer_end).
        iab_in_weight_pass: also apply IAB in the forward pass that estimates
            the modality weights (w_a, w_v), as described in the paper.
        return_weights: also return {'w_a', 'w_v'}.
    """
    use_cuda = torch.cuda.is_available()
    run_device = torch.device('cuda' if use_cuda else 'cpu')
    dtype = torch.bfloat16 if use_cuda else torch.float32

    # ------------------------------------------------------------------
    # 1. Inputs of the four branches
    # ------------------------------------------------------------------
    tensors = []
    for image_or_video, modal in zip(image_or_videos, modals):
        if modal == 'text' or image_or_video is None:
            tensors.append(None)
        else:
            if isinstance(image_or_video, dict):
                tensor = {k: v.to(dtype=dtype).to(run_device) for k, v in image_or_video.items()}
            else:
                tensor = image_or_video.to(dtype=dtype).to(run_device)
            tensors.append([(tensor, modal)])
    tensor_va, tensor_v, tensor_a = tensors[0], tensors[1], tensors[2]

    if not isinstance(instruct, str):
        raise ValueError(f"Unsupported type of instruct: {type(instruct)}")

    if tensor_va is not None:
        message_head = [{'role': 'user', 'content': DEFAULT_VIDEO_TOKEN + '\n' + "Question: " + instruct + "\n" + add_prompt}]
        message_va = [{'role': 'user', 'content': DEFAULT_VIDEO_TOKEN + '\n' + instruct}]
    else:
        message_head = [{'role': 'user', 'content': "Question: " + instruct + "\n" + add_prompt}]
        message_va = [{'role': 'user', 'content': instruct}]
    message_v = [{'role': 'user', 'content': DEFAULT_VIDEO_TOKEN + '\n' + instruct}]
    if tensor_a is not None:
        message_a = [{'role': 'user', 'content': DEFAULT_AUDIO_TOKEN + '\n' + instruct}]
    else:
        message_a = [{'role': 'user', 'content': instruct}]
    message_t = [{'role': 'user', 'content': instruct}]

    if model.config.model_type in ['videollama2', 'videollama2_mistral', 'videollama2_mixtral']:
        system_message = [{'role': 'system', 'content': LLAMA_SYSTEM_PROMPT}]
    else:
        system_message = []

    def encode(messages, modal_token):
        prompt = tokenizer.apply_chat_template(copy.deepcopy(system_message + messages),
                                               tokenize=False, add_generation_prompt=True)
        ids = tokenizer_multimodal_token(prompt, tokenizer, modal_token, return_tensors='pt')
        ids = ids.unsqueeze(0).long().to(run_device)
        return ids, ids.ne(tokenizer.pad_token_id).long().to(run_device)

    input_ids_head, attention_masks_head = encode(message_head, DEFAULT_VIDEO_TOKEN)
    input_ids_va, attention_masks_va = encode(message_va, DEFAULT_VIDEO_TOKEN)
    input_ids_v, attention_masks_v = encode(message_v, DEFAULT_VIDEO_TOKEN)
    input_ids_a, attention_masks_a = encode(message_a, DEFAULT_AUDIO_TOKEN)
    input_ids_t, attention_masks_t = encode(message_t, None)

    with torch.inference_mode():
        eos_id = tokenizer.eos_token_id
        device = input_ids_va.device

        # --------------------------------------------------------------
        # 2. IAB hook on k_proj:  K_V' = K_V + gamma * (mean(K_A) - mean(K_V))  (Eq. 5-6)
        # --------------------------------------------------------------
        target_layers = list(range(layer_start, layer_end))

        vid_tok_id = tokenizer.convert_tokens_to_ids(DEFAULT_VIDEO_TOKEN)
        vid_tok_id = -201 if vid_tok_id is None or isinstance(vid_tok_id, str) else vid_tok_id
        try:
            start_idx = (input_ids_va[0] == vid_tok_id).nonzero(as_tuple=True)[0][0].item()
        except Exception:
            start_idx = 34

        state = {'apply': True, 'is_b0': True}
        shift_vec_cache = {}

        def get_iab_hook(layer_idx):
            def hook(module, inputs, output):
                if not state['apply']:
                    return output
                key_states = output[0] if isinstance(output, tuple) else output
                if key_states.shape[1] <= 1 or layer_idx not in target_layers:
                    return output

                modified = key_states.clone()
                seq_len = key_states.shape[1]
                if state['is_b0']:
                    text_and_special = input_ids_va.shape[1] - 1
                    pad_len = seq_len - text_and_special - NUM_VIDEO_TOKENS - NUM_AUDIO_TOKENS
                else:
                    text_and_special = input_ids_v.shape[1] - 1
                    pad_len = seq_len - text_and_special - NUM_VIDEO_TOKENS
                real_start_idx = pad_len + start_idx

                for b in range(key_states.shape[0]):
                    v_sl = slice(real_start_idx, real_start_idx + NUM_VIDEO_TOKENS)
                    if layer_idx not in shift_vec_cache:
                        if not state['is_b0']:
                            continue
                        a_sl = slice(real_start_idx + NUM_VIDEO_TOKENS,
                                     real_start_idx + NUM_VIDEO_TOKENS + NUM_AUDIO_TOKENS)
                        k_v = modified[b, v_sl, :]
                        k_a = modified[b, a_sl, :]
                        # gamma * dK, with dK = mean(K_A) - mean(K_V)  (Eq. 5)
                        shift_vec_cache[layer_idx] = gamma * (
                            k_a.mean(dim=0, keepdim=True) - k_v.mean(dim=0, keepdim=True)
                        )
                    modified[b, v_sl, :] += shift_vec_cache[layer_idx]   # K_V' = K_V + gamma * dK  (Eq. 6)

                return (modified,) + output[1:] if isinstance(output, tuple) else modified
            return hook

        handles = []
        try:
            for layer in target_layers:
                lm = model.get_model().layers[layer]
                handles.append(lm.self_attn.k_proj.register_forward_hook(get_iab_hook(layer)))

            # ----------------------------------------------------------
            # 3. Modality weights (w_a, w_v) from the modality query prompt
            # ----------------------------------------------------------
            audio_idx = tokenizer.encode("audio")[0]
            video_idx = tokenizer.encode("video")[0]

            if tensor_va is not None:
                state['apply'] = iab_in_weight_pass
                state['is_b0'] = True
                out_head = model(
                    input_ids_head,
                    attention_mask=attention_masks_head,
                    images=tensor_va,
                    use_cache=False,
                    pad_token_id=eos_id,
                )
                av_logits = torch.tensor([
                    out_head.logits[0, -1, audio_idx].item(),
                    out_head.logits[0, -1, video_idx].item(),
                ])
                w_a, w_v = torch.softmax(av_logits, dim=0).tolist()   # relevance w_M (Sec. 3.2, following MAD)
                del out_head
                shift_vec_cache.clear()   # recompute the shift from the va branch below
                if use_cuda:
                    torch.cuda.empty_cache()
            else:
                w_a, w_v = 0.0, 1.0

            # ----------------------------------------------------------
            # 4. Prefill the four branches (IAB on va and v only)
            # ----------------------------------------------------------
            # (input_ids, attention_mask, images, apply IAB, is audio-visual branch)
            branch_configs = [
                (input_ids_va, attention_masks_va, tensor_va, True, True),
                (input_ids_v, attention_masks_v, tensor_v, True, False),
                (input_ids_a, attention_masks_a, tensor_a, False, None),
                (input_ids_t, attention_masks_t, None, False, None),
            ]
            branches, step_logits = [], []
            for inp_ids, attn_mask, vision, use_iab, is_b0 in branch_configs:
                state['apply'] = use_iab
                if is_b0 is not None:
                    state['is_b0'] = is_b0
                out = model(
                    inp_ids,
                    attention_mask=attn_mask,
                    images=vision,
                    use_cache=True,
                    pad_token_id=eos_id,
                )
                branches.append({"past": _past_to(out.past_key_values, 'cpu')})
                step_logits.append(out.logits[:, -1, :].detach().cpu().float())
                del out
                if use_cuda:
                    torch.cuda.empty_cache()
        finally:
            state['apply'] = False
            for h in handles:
                h.remove()
            shift_vec_cache.clear()

        # --------------------------------------------------------------
        # 5. Greedy decoding with SCMC
        # --------------------------------------------------------------
        generated = []
        for step in range(max_new_tokens):
            logit_va = step_logits[0].squeeze(0)
            logit_v = step_logits[1].squeeze(0)
            logit_a = step_logits[2].squeeze(0)
            logit_q = step_logits[3].squeeze(0)

            # confidence gate r_M = sigmoid(k * (z_M - tau))  (Eq. 10)
            r_v = torch.sigmoid(torch.tensor((_confidence_margin(logit_v) - tau_v) * k_gate_v)).item()
            r_a = torch.sigmoid(torch.tensor((_confidence_margin(logit_a) - tau_a) * k_gate_a)).item()

            # c_M = w_M * r_M  (Eq. 11)
            c_a = w_a * r_a
            c_v = w_v * r_v

            suppress_a = torch.clamp(logit_va - logit_a, min=0)   # D_a^-  (Eq. 4, 8)
            restore_a = torch.clamp(logit_a - logit_q, min=0)     # D_a^+  (Eq. 3, 7)
            suppress_v = torch.clamp(logit_va - logit_v, min=0)   # D_v^-  (Eq. 4, 8)
            restore_v = torch.clamp(logit_v - logit_q, min=0)     # D_v^+  (Eq. 3, 7)

            # audio correction + visual correction  (Eq. 12)
            correction_full = (c_a * (alpha_res_a * restore_a - alpha_sup_a * suppress_a)
                               + c_v * (beta_res_v * restore_v - beta_sup_v * suppress_v))

            final_logit = logit_va + correction_full   # logit_SCMC  (Eq. 12)

            if debug:
                print(f"[step {step}] r_a={r_a:.3f} r_v={r_v:.3f} | w_a={w_a:.3f} w_v={w_v:.3f} | c_a={c_a:.3f} c_v={c_v:.3f}")

            next_token = int(torch.argmax(final_logit))
            generated.append(next_token)
            if next_token == eos_id:
                break

            next_tok = torch.tensor([[next_token]], device=device, dtype=torch.long)
            new_logits = []
            for b in branches:
                past_gpu = _past_to(b["past"], device)
                out = model(
                    next_tok, attention_mask=None, images=None,
                    use_cache=True, past_key_values=past_gpu, pad_token_id=eos_id,
                )
                b["past"] = _past_to(out.past_key_values, 'cpu')
                new_logits.append(out.logits[:, -1, :].detach().cpu().float())
                del out, past_gpu
            step_logits = new_logits

        del branches, step_logits
        text = tokenizer.decode(generated, skip_special_tokens=True)

    if debug:
        print(text)
    if return_weights:
        return text, {'w_a': w_a, 'w_v': w_v}
    return text

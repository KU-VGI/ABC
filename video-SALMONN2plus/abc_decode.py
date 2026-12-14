"""ABC: Attention Balancing and Cross-Modal Correction for video-SALMONN 2+.

* IAB: in layers [layer_start, layer_end) the rotated visual keys are shifted
  towards the audio keys,  K_V' = K_V + gamma * (mean(K_A) - mean(K_V))  (Eq. 5-6).
  It is applied by wrapping the model's RoPE function, so the shift acts on
  the keys after the rotary embedding. The shift is computed from the
  audio-visual branch and reused for the video-only branch.
* SCMC: four branches (va, v, a, q) are decoded in lockstep and
      logit = logit_va + sum_M w_M * r_M * (res_M * D_M^+ - sup_M * D_M^-)   (Eq. 11-12)
  with D_M^- = max(logit_va - logit_M, 0) (Eq. 4, 8), D_M^+ = max(logit_M - logit_q, 0) (Eq. 3, 7)
  and r_M = sigmoid(k * (margin(logit_M) - tau)) (Eq. 9-10).

Equation numbers refer to the paper.
"""
import functools

import torch
import qwenvl.model.modeling_qwen2_5_vl as qwen_mod

from salmonn_io import BranchState, forward_prefill, modality_weights, prepare_inputs, step_all_branches

ROPE_FN_NAME = "apply_multimodal_rotary_pos_emb"
K_SEQ_DIM = 2


def locate_span(input_ids, token_id):
    """(start, length) of the placeholder tokens `token_id` in input_ids."""
    if token_id is None:
        return None
    pos = (input_ids[0] == token_id).nonzero(as_tuple=True)[0]
    if pos.numel() == 0:
        return None
    return pos[0].item(), pos.numel()


def install_iab(decoder_layers, target_layers, gamma, video_span_va, audio_span_va, video_span_v):
    """Wrap the RoPE function so that keys of the target layers are shifted."""
    shift_vec_cache = {}
    state = {"apply": False, "is_va": True, "layer": None, "cache": shift_vec_cache}
    target_set = set(target_layers)

    # record which decoder layer is running
    def make_pre_hook(layer_idx):
        def pre_hook(module, args, kwargs):
            state["layer"] = layer_idx
        return pre_hook

    pre_handles = [
        decoder_layers[i].self_attn.register_forward_pre_hook(make_pre_hook(i), with_kwargs=True)
        for i in range(len(decoder_layers))
    ]

    orig_rope_fn = getattr(qwen_mod, ROPE_FN_NAME)

    @functools.wraps(orig_rope_fn)
    def patched_rope_fn(*args, **kwargs):
        q_embed, k_embed = orig_rope_fn(*args, **kwargs)
        layer_idx = state["layer"]
        if not state["apply"] or layer_idx not in target_set or k_embed.shape[K_SEQ_DIM] <= 1:
            return q_embed, k_embed

        if state["is_va"]:
            if video_span_va is None or audio_span_va is None:
                return q_embed, k_embed
            v_start, v_len = video_span_va
            a_start, a_len = audio_span_va
            v_sl = slice(v_start, v_start + v_len)
            a_sl = slice(a_start, a_start + a_len)
            if layer_idx not in shift_vec_cache:
                k_v = k_embed[:, :, v_sl, :]
                k_a = k_embed[:, :, a_sl, :]
                # stores -gamma * dK, with dK = mean(K_A) - mean(K_V)  (Eq. 5)
                shift_vec_cache[layer_idx] = gamma * (k_v.mean(dim=2, keepdim=True) - k_a.mean(dim=2, keepdim=True))
            # subtracting -gamma * dK gives K_V' = K_V + gamma * dK  (Eq. 6)
            k_embed[:, :, v_sl, :] -= shift_vec_cache[layer_idx]
        else:
            if layer_idx not in shift_vec_cache or video_span_v is None:
                return q_embed, k_embed
            v_start, v_len = video_span_v
            k_embed[:, :, slice(v_start, v_start + v_len), :] -= shift_vec_cache[layer_idx]   # Eq. 6, shift from the va branch
        return q_embed, k_embed

    setattr(qwen_mod, ROPE_FN_NAME, patched_rope_fn)

    def cleanup():
        setattr(qwen_mod, ROPE_FN_NAME, orig_rope_fn)
        for h in pre_handles:
            h.remove()
        shift_vec_cache.clear()

    return state, cleanup


def _confidence_margin(logits, k=2):
    """Prediction margin z_M = l_M^[1] - l_M^[2] of a branch (Eq. 9)."""
    top2 = torch.topk(logits, k).values
    return (top2[0] - top2[1]).item()


def abc_decode(model, tokenizer, branches, device,
               layer_start=29, layer_end=32, gamma=0.7,
               tau=2.0, k=1.0,
               alpha_sup=0.3, alpha_res=1.2,
               beta_sup=1.0, beta_res=1.2,
               iab_in_weight_pass=True,
               max_new_tokens=64, return_weights=False):
    """Generate an answer with ABC.

    branches: dict with the inputs "head", "va", "v", "a", "t" (salmonn_io.build_branches).
    iab_in_weight_pass: also apply IAB in the forward pass that estimates the
        modality weights (w_a, w_v), as described in the paper.
    """
    decoder_layers = model.model.layers
    target_layers = list(range(layer_start, layer_end))

    video_id = getattr(model.config, "video_token_id", None)
    audio_id = getattr(model.config, "audio_token_id", None)
    video_span_va = locate_span(branches["va"]["input_ids"], video_id)
    audio_span_va = locate_span(branches["va"]["input_ids"], audio_id)
    video_span_v = locate_span(branches["v"]["input_ids"], video_id)

    state, cleanup = install_iab(decoder_layers, target_layers, gamma,
                                 video_span_va, audio_span_va, video_span_v)

    order = ("va", "v", "a", "t")
    states, step_logits = {}, {}
    try:
        # modality weights (w_a, w_v). The media tokens come before the text in
        # both prompts, so the spans of the va branch also hold for this pass.
        state["apply"] = iab_in_weight_pass
        state["is_va"] = True
        w_a, w_v, _ = modality_weights(model, branches["head"], tokenizer, device)
        state["cache"].clear()   # recompute the shift from the va branch below

        # prefill: IAB on the audio-visual and video-only branches
        with torch.inference_mode():
            for key in order:
                state["apply"] = key in ("va", "v")
                state["is_va"] = key == "va"
                inputs = prepare_inputs(branches[key], device)
                past, logits = forward_prefill(model, inputs)
                states[key] = BranchState(past, inputs["attention_mask"], inputs["position_ids"])
                step_logits[key] = logits
    finally:
        state["apply"] = False
        cleanup()

    eos_id = tokenizer.eos_token_id
    generated = []
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            logit_va = step_logits["va"].squeeze(0)
            logit_v = step_logits["v"].squeeze(0)
            logit_a = step_logits["a"].squeeze(0)
            logit_q = step_logits["t"].squeeze(0)

            # r_M = sigmoid(k * (z_M - tau))  (Eq. 10)
            r_v = torch.sigmoid(torch.tensor((_confidence_margin(logit_v) - tau) * k)).item()
            r_a = torch.sigmoid(torch.tensor((_confidence_margin(logit_a) - tau) * k)).item()
            # c_M = w_M * r_M  (Eq. 11)
            c_a = w_a * r_a
            c_v = w_v * r_v

            suppress_a = torch.clamp(logit_va - logit_a, min=0)   # D_a^-  (Eq. 4, 8)
            restore_a = torch.clamp(logit_a - logit_q, min=0)     # D_a^+  (Eq. 3, 7)
            suppress_v = torch.clamp(logit_va - logit_v, min=0)   # D_v^-  (Eq. 4, 8)
            restore_v = torch.clamp(logit_v - logit_q, min=0)     # D_v^+  (Eq. 3, 7)

            # Eq. 12 with the sign flipped: logit_va - (sup - res) = logit_va + (res - sup)
            correction = (c_a * (alpha_sup * suppress_a - alpha_res * restore_a)
                           + c_v * (beta_sup * suppress_v - beta_res * restore_v))
            final_logit = logit_va - correction   # logit_SCMC  (Eq. 12)

            next_token = int(torch.argmax(final_logit))
            generated.append(next_token)
            if next_token == eos_id:
                break
            step_logits = step_all_branches(model, states, next_token, device, order)

    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    if return_weights:
        return text, {'w_a': w_a, 'w_v': w_v}
    return text

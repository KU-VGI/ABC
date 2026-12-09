"""Model loading, branch inputs and KV-cache stepping for video-SALMONN 2+.

Requires the official video-SALMONN 2 code (video_SALMONN2_plus/) on the
Python path; see config.add_salmonn_to_path().
"""
import copy
import types

import torch
from qwenvl.data.dataset import IGNORE_INDEX, make_supervised_data_module, preprocess_qwen_2_visual
from qwenvl.data.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast
from qwenvl.model.modeling_qwen2_5_vl import video_SALMONN2_plus
from qwenvl.train.argument import DataArguments
from transformers import AutoTokenizer, WhisperFeatureExtractor

ATTN_IMPLEMENTATION = "sdpa"


# ---------------------------------------------------------------------------
# Model and data processor (same settings as the official inference.py)
# ---------------------------------------------------------------------------
def prepare_data_args(model_path):
    data_args = DataArguments()
    data_args.video_max_frames = 32
    data_args.video_min_frames = 16
    data_args.base_interval = 0.1
    data_args.max_pixels = 61250
    data_args.video_max_frame_pixels = 61250
    data_args.run_test = True
    data_args.image_processor = Qwen2VLImageProcessorFast.from_pretrained(model_path)
    data_args.audio_processor = WhisperFeatureExtractor(
        feature_size=data_args.feature_size,
        sampling_rate=data_args.sampling_rate,
        hop_length=data_args.hop_length,
        chunk_length=data_args.chunk_length,
    )
    data_args.model_type = "qwen2.5vl"
    return data_args


def load_model_and_data(model_path, device):
    if isinstance(device, torch.device) and device.type == 'cuda' and device.index is None:
        device = torch.device(f'cuda:{torch.cuda.current_device()}')
    torch.cuda.set_device(device)

    data_args = prepare_data_args(model_path)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, model_max_length=131072, padding_side="right", use_fast=False,
    )
    model = video_SALMONN2_plus.from_pretrained(
        model_path, attn_implementation=ATTN_IMPLEMENTATION, torch_dtype=torch.bfloat16,
    )
    model.to(device)
    model.eval()

    test_data = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)["train_dataset"]
    patch_text_only_get_item(test_data)
    return model, tokenizer, test_data


# ---------------------------------------------------------------------------
# Branch inputs
# ---------------------------------------------------------------------------
def build_item(test_data, video_path=None, audio_path=None, use_audio=False, question="", add_prompt=""):
    conv_text = ""
    if video_path is not None:
        conv_text += "<video>\n"
    if audio_path is not None:
        conv_text += "<audio>\n"
    conv_text += ("Question: " + question + "\n" + add_prompt) if add_prompt else question

    input_dict = {"conversations": [{"from": "human", "value": conv_text}, {"from": "gpt", "value": ""}]}
    if video_path is not None:
        input_dict["video"] = video_path
        input_dict["use_audio"] = use_audio
    if audio_path is not None:
        input_dict["audio"] = audio_path
    return test_data._get_item(input_dict)


def build_branches(test_data, va_video, v_video, a_source, question, add_prompt):
    """Inputs of the weight pass (head) and the four decoding branches.

    va_video: video file whose video and audio streams form the audio-visual input
    v_video:  video file used for the video-only branch
    a_source: file whose audio stream is used for the audio-only branch
    """
    return {
        "head": build_item(test_data, video_path=va_video, use_audio=True, question=question, add_prompt=add_prompt),
        "va": build_item(test_data, video_path=va_video, use_audio=True, question=question),
        "v": build_item(test_data, video_path=v_video, use_audio=False, question=question),
        "a": build_item(test_data, audio_path=a_source, question=question),
        "t": build_item(test_data, question=question),
    }


def prepare_inputs(inputs, device):
    inputs = dict(inputs)
    for k in ["video", "image", "prompt", "ref", "audio", "use_audio", "should_use", "train_type"]:
        inputs.pop(k, None)
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}


# ---------------------------------------------------------------------------
# Prefill / one-token step with a KV cache
# ---------------------------------------------------------------------------
def forward_prefill(model, inputs):
    try:
        out = model(**inputs, use_cache=True, num_logits_to_keep=1)
    except TypeError:
        try:
            out = model(**inputs, use_cache=True, logits_to_keep=1)
        except TypeError:
            out = model(**inputs, use_cache=True)
    return out.past_key_values, out.logits[:, -1, :].detach().cpu().float()


def forward_step(model, next_token, past_key_values, attention_mask, position_ids, device):
    next_tok = torch.tensor([[next_token]], device=device, dtype=torch.long)
    new_attn = torch.cat([attention_mask, torch.ones((1, 1), device=device, dtype=attention_mask.dtype)], dim=1)
    next_pos = position_ids[..., -1:] + 1  # [3, batch, 1]
    new_pos = torch.cat([position_ids, next_pos], dim=-1)
    out = model(
        input_ids=next_tok,
        attention_mask=new_attn,
        position_ids=next_pos,
        past_key_values=past_key_values,
        use_cache=True,
    )
    return out.past_key_values, out.logits[:, -1, :].detach().cpu().float(), new_attn, new_pos


class BranchState:
    def __init__(self, past, attn_mask, position_ids):
        self.past = past
        self.attn_mask = attn_mask
        self.position_ids = position_ids


def step_all_branches(model, states, next_token, device, order):
    new_logits = {}
    for key in order:
        s = states[key]
        s.past, logits, s.attn_mask, s.position_ids = forward_step(
            model, next_token, s.past, s.attn_mask, s.position_ids, device
        )
        new_logits[key] = logits
    return new_logits


def modality_weights(model, head_inputs, tokenizer, device):
    """Modality relevance from the modality query prompt.

    Softmax over the next-token logits of "audio", "video" and "both";
    w_a and w_v are the first two probabilities.
    """
    inputs = prepare_inputs(head_inputs, device)
    with torch.inference_mode():
        out = model(**inputs, use_cache=False)
    audio_idx = tokenizer.encode("audio")[0]
    video_idx = tokenizer.encode("video")[0]
    both_idx = tokenizer.encode("both")[0]
    logits = torch.tensor([
        out.logits[0, -1, audio_idx].item(),
        out.logits[0, -1, video_idx].item(),
        out.logits[0, -1, both_idx].item(),
    ])
    w_a, w_v, w_both = torch.softmax(logits, dim=0).tolist()
    del out
    torch.cuda.empty_cache()
    return w_a, w_v, w_both


# ---------------------------------------------------------------------------
# Fix for text-only inputs in the official dataset._get_item
# ---------------------------------------------------------------------------
# The official _get_item fails when an item has no video/image/audio (needed
# for the text-only branch): (1) `labels` is empty, (2) `sources` is rebound
# to the conversation list. This is the official implementation with those two
# fixes; everything else is unchanged.
def _get_item_text_only_safe(self, sources):
    if not isinstance(sources, list):
        sources = [sources]
    assert len(sources) == 1, "Don't know why it is wrapped to a list"
    orig_source0 = sources[0]

    grid_thw_merged = None
    video_grid_thw_merged = None
    grid_thw = None
    video_grid_thw = None
    second_per_grid_ts = None
    audio = None
    audio_lengths = None

    if "image" in sources[0]:
        image_file = sources[0]["image"]
        if isinstance(image_file, list):
            if len(image_file) > 1:
                results = [self.process_image_unified(f) for f in image_file]
                image, grid_thw = zip(*results)
            else:
                image, grid_thw = self.process_image_unified(image_file[0])
                image = [image]
        else:
            image, grid_thw = self.process_image_unified(image_file)
            image = [image]
        grid_thw_merged = copy.deepcopy(grid_thw)
        if not isinstance(grid_thw, (list, tuple)):
            grid_thw_merged = [grid_thw_merged]
            grid_thw = [grid_thw]
        grid_thw_merged = [m.prod() // self.data_args.image_processor.merge_size ** 2 for m in grid_thw_merged]

    if "video" in sources[0]:
        video_file = sources[0]["video"]
        if isinstance(video_file, list):
            if len(video_file) > 1:
                results = [self.process_video(f) for f in video_file]
                video, video_grid_thw, second_per_grid_ts = zip(*results)
            else:
                video_file = video_file[0]
                video, video_grid_thw, second_per_grid_ts = self.process_video(video_file)
                video = [video]
        else:
            video, video_grid_thw, second_per_grid_ts = self.process_video(video_file)
            video = [video]
        if "use_audio" in sources[0] and sources[0]["use_audio"]:
            audio, audio_lengths = self.process_audio(video_file)
        else:
            audio, audio_lengths = None, None
        video_grid_thw_merged = copy.deepcopy(video_grid_thw)
        if not isinstance(video_grid_thw, (list, tuple)):
            video_grid_thw_merged = [video_grid_thw_merged]
            video_grid_thw = [video_grid_thw]

    if "audio" in sources[0]:
        audio, audio_lengths = self.process_audio(sources[0]["audio"])

    chat_sources = copy.deepcopy([e["conversations"] for e in sources])
    data_dict = preprocess_qwen_2_visual(
        chat_sources,
        self.tokenizer,
        grid_thw_image=grid_thw_merged if grid_thw_merged else None,
        grid_thw_video=video_grid_thw_merged if video_grid_thw_merged else None,
        audio_lengths=audio_lengths if audio_lengths else None,
        merge_size=self.data_args.image_processor.merge_size,
        second_per_grid_ts=second_per_grid_ts if second_per_grid_ts else None,
    )
    position_ids, _ = self.get_rope_index(
        self.data_args.image_processor.merge_size,
        data_dict["input_ids"],
        image_grid_thw=torch.stack(grid_thw, dim=0) if grid_thw else None,
        video_grid_thw=torch.stack(video_grid_thw, dim=0) if video_grid_thw else None,
        second_per_grid_ts=second_per_grid_ts if second_per_grid_ts else None,
        audio_lengths=audio_lengths if audio_lengths else None,
    )

    if "image" not in orig_source0 and "video" not in orig_source0 and "audio" not in orig_source0:
        position_ids = torch.arange(0, data_dict["input_ids"].size(1)).view(1, -1).unsqueeze(0).expand(3, -1, -1)

    data_dict["position_ids"] = position_ids
    data_dict["attention_mask"] = [data_dict["input_ids"][0].size(0)]

    if "image" in orig_source0:
        data_dict["pixel_values"] = torch.cat(image, dim=0)
        data_dict["image_grid_thw"] = torch.cat([t.unsqueeze(0) for t in grid_thw], dim=0)
    elif "video" in orig_source0:
        data_dict["pixel_values_videos"] = torch.cat(video, dim=0)
        data_dict["video_grid_thw"] = torch.cat([t.unsqueeze(0) for t in video_grid_thw], dim=0)

    if audio is not None:
        audio = torch.cat(audio, dim=0)
    data_dict["audio_feature"] = audio
    data_dict["audio_lengths"] = audio_lengths

    if data_dict.get("chosen_ids") is None and self.data_args.train_type != "grpo":
        data_dict["train_type"] = "sft"
    else:
        data_dict["train_type"] = self.data_args.train_type

    if self.data_args.run_test:
        labels = data_dict.pop("labels", None)
        if labels is not None and len(labels) > 0:
            len_input = int((labels[0] == IGNORE_INDEX).sum())
        else:  # text-only item
            len_input = data_dict["input_ids"].size(1)
        data_dict["input_ids"] = data_dict["input_ids"][:, :len_input]
        data_dict["position_ids"] = data_dict["position_ids"][:, :, :len_input]
        data_dict["attention_mask"] = torch.ones_like(data_dict["input_ids"])

        data_dict["video"] = orig_source0.get("video", None)
        data_dict["image"] = orig_source0.get("image", None)
        data_dict["audio"] = orig_source0.get("audio", None)
        data_dict["use_audio"] = orig_source0.get("use_audio", False)
        data_dict["prompt"] = orig_source0["conversations"][0]
        data_dict["ref"] = orig_source0["conversations"][1]["value"]
        data_dict["should_use"] = orig_source0.get("should_use", True)
        for key in ("chosen_ids", "reject_ids", "chosen_labels", "reject_labels", "audio_lengths"):
            data_dict.pop(key, None)

    return data_dict


def patch_text_only_get_item(test_data):
    test_data._get_item = types.MethodType(_get_item_text_only_safe, test_data)

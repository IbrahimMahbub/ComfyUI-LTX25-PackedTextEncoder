import gc
import hashlib
import logging
import os
import sys
import types

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

import comfy.model_management
import comfy.text_encoders.gemma4
import comfy.text_encoders.lt
import folder_paths

DEFAULT_REPO = "topabaem/LTX-2.5-Text-Encoder-4bit-8GB"
DEFAULT_WEIGHTS = "A3.packed.safetensors"
PACKED_SUFFIX = ".packed.safetensors"
REVISION = "03b5f642539fea362141688bac5548247e030267"
# ltx_packed_codec.py is Python fetched from the internet. Only the reviewed version is executed, so that a
# workflow pointing repo_id somewhere else cannot run arbitrary code.
CODEC_SHA256 = "1a427fded2bd47505ce56279e1e8ed7112abc284dfedd6d2b09f805debb13c51"


def local_packed_files():
    return [f for f in folder_paths.get_filename_list("text_encoders") if f.endswith(PACKED_SUFFIX)]


def download(repo_id, filename):
    # A pinned commit is served from the Hugging Face cache without touching the network.
    return hf_hub_download(repo_id, filename, revision=REVISION if repo_id == DEFAULT_REPO else None)


def resolve_weights(repo_id, filename):
    local = local_packed_files()
    for name in local:
        if name == filename:
            return folder_paths.get_full_path_or_raise("text_encoders", name)
    for name in local:
        if os.path.basename(name) == filename:
            return folder_paths.get_full_path_or_raise("text_encoders", name)
    if os.path.basename(filename) != filename or not filename.endswith(PACKED_SUFFIX):
        raise ValueError(f"'{filename}' is not a {PACKED_SUFFIX} file in models/text_encoders")
    return download(repo_id, filename)


def resolve_support_file(repo_id, weights_path, filename):
    for folder in [os.path.dirname(weights_path)] + folder_paths.get_folder_paths("text_encoders"):
        path = os.path.join(folder, *filename.split("/"))
        if os.path.isfile(path):
            return path
    return download(repo_id, filename)


def load_codec(path):
    with open(path, "rb") as f:
        source = f.read().replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != CODEC_SHA256:
        raise RuntimeError(f"{path} is not the reviewed ltx_packed_codec.py (revision {REVISION[:8]}). Delete it to download the reviewed copy.")
    codec = types.ModuleType("ltx_packed_codec")
    codec.__file__ = path
    sys_path = list(sys.path)
    exec(compile(source, path, "exec"), codec.__dict__)
    sys.path[:] = sys_path  # the codec prepends its own directory on import
    return codec


class PackedEncoder:
    """The LTX25_PACKED_ENCODER handle. Weights load on the first encode and reload after unload()."""

    def __init__(self, repo_id, weights_filename, resident, unload_after_encode):
        self.resident = resident
        self.unload_after_encode = unload_after_encode
        self.weights_path = resolve_weights(repo_id, weights_filename)
        self.config_dir = os.path.dirname(resolve_support_file(repo_id, self.weights_path, "encoder-hf/config.json"))
        self.codec = load_codec(resolve_support_file(repo_id, self.weights_path, "ltx_packed_codec.py"))
        with safe_open(self.weights_path, framework="pt") as f:
            tokenizer_json = f.get_tensor("tokenizer_json").numpy().tobytes()
        tokenizer_class = comfy.text_encoders.lt.ltxav_gemma4_tokenizer(comfy.text_encoders.gemma4.Gemma4_12B.tokenizer)
        self.tokenizer = tokenizer_class(tokenizer_data={"tokenizer_json": tokenizer_json})
        self.model = None

    def load(self):
        device = comfy.model_management.get_torch_device()
        if self.model is not None:
            self.to(device)
            return
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        logging.info(f"LTX25 packed encoder: loading {self.weights_path}")
        try:
            self.model = self.codec.load_packed_model(self.config_dir, self.weights_path, resident=self.resident, device=str(device))
        except SystemExit as e:  # the codec reports errors this way, which would take down the prompt worker
            raise RuntimeError(f"LTX25 packed encoder: {e}") from e

    def to(self, device):
        if self.model is not None:
            self.model.to(device)
            comfy.model_management.soft_empty_cache()
        return self

    def unload(self):
        self.model = None
        gc.collect()
        comfy.model_management.soft_empty_cache()

    def tokenize(self, text):
        ids = [token for token, _ in self.tokenizer.tokenize_with_weights(text)["gemma4"][0]]
        padding = next(i for i, token in enumerate(ids) if token != 0)
        return ids, len(ids) - padding

    def hidden_states(self, text):
        """gemma4-raw-intermediate-slots-v1: [tokens, 3840, 49] on the CPU, cropped to the unpadded tail.

        Slots 0-47 are the raw input of each decoder layer, slot 48 is the output of the final norm.
        """
        ids, tokens = self.tokenize(text)
        text_model = self.model.language_model
        device = comfy.model_management.get_torch_device()
        input_ids = torch.tensor([ids], device=device)
        attention_mask = torch.zeros_like(input_ids)
        attention_mask[:, -tokens:] = 1
        position_ids = torch.arange(len(ids), device=device).unsqueeze(0)

        slots = []

        def keep(hidden):
            slots.append(hidden[0, -tokens:].cpu())

        hooks = [layer.register_forward_pre_hook(lambda module, args: keep(args[0])) for layer in text_model.layers]
        hooks.append(text_model.norm.register_forward_hook(lambda module, args, output: keep(output)))
        try:
            text_model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        return torch.stack(slots, dim=-1)

    def project(self, hidden):
        """The LTX-2.5 dual linear projection (comfy.text_encoders.lt.DualLinearProjection), run on the CPU.

        The two tables are [4096, 188160] and [2048, 188160], so they are decoded a few hundred rows at a time.
        """
        source_dim = hidden.shape[1]
        x = hidden.float()
        x = (x * torch.rsqrt(x.square().mean(dim=1, keepdim=True) + 1e-6)).flatten(start_dim=1)
        reader = self.codec.PackedCheckpoint(self.weights_path)
        out = []
        for branch in ("video", "audio"):
            name = f"text_embedding_projection.{branch}_aggregate_embed."
            scale = (reader.row_count(name + "weight") / source_dim) ** 0.5
            out.append(self.codec.packed_linear_apply(reader, name + "weight", x * scale, bias=reader.get_tensor(name + "bias").float()))
        return torch.cat(out, dim=-1)

    def encode(self, prompts):
        try:
            self.load()
            hidden = [self.hidden_states(prompt) for prompt in prompts]
        finally:
            if self.unload_after_encode:
                self.unload()

        # All prompts share one pass over the projection tables, which costs far more than the extra tokens.
        conds = self.project(torch.cat(hidden)).to(comfy.model_management.intermediate_device())
        return [[[cond.unsqueeze(0), {"pooled_output": None, "unprocessed_ltxav_embeds": True}]] for cond in conds.split([len(h) for h in hidden])]

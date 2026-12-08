import torch

from .encoder import DEFAULT_REPO, DEFAULT_WEIGHTS, PackedEncoder, local_packed_files


class LTX25PackedEncoderLoader:
    @classmethod
    def INPUT_TYPES(cls):
        weights = [DEFAULT_WEIGHTS] + [f for f in local_packed_files() if f != DEFAULT_WEIGHTS]
        return {"required": {
            "repo_id": ("STRING", {"default": DEFAULT_REPO}),
            "weights_filename": (weights, {"default": DEFAULT_WEIGHTS}),
            "resident": ("BOOLEAN", {"default": True, "tooltip": "Keep the weights 4-bit in VRAM (~9.7 GB). Off dequantizes to bfloat16, which needs about 26 GB of VRAM."}),
            "unload_after_encode": ("BOOLEAN", {"default": True, "tooltip": "Free the encoder before the diffusion model loads."}),
        }}

    RETURN_TYPES = ("LTX25_PACKED_ENCODER",)
    RETURN_NAMES = ("packed_encoder",)
    FUNCTION = "load"
    CATEGORY = "LTX25/packed text encoder"

    def load(self, repo_id, weights_filename, resident, unload_after_encode):
        return (PackedEncoder(repo_id, weights_filename, resident, unload_after_encode),)


class LTX25PackedTextEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "packed_encoder": ("LTX25_PACKED_ENCODER",),
                "positive": ("STRING", {"multiline": True, "dynamicPrompts": True}),
            },
            "optional": {
                "negative": ("STRING", {"multiline": True, "dynamicPrompts": True, "default": ""}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING")
    RETURN_NAMES = ("positive", "negative")
    FUNCTION = "encode"
    CATEGORY = "LTX25/packed text encoder"

    @torch.inference_mode()
    def encode(self, packed_encoder, positive, negative=""):
        return tuple(packed_encoder.encode([positive, negative]))


NODE_CLASS_MAPPINGS = {
    "LTX25PackedEncoderLoader": LTX25PackedEncoderLoader,
    "LTX25PackedTextEncode": LTX25PackedTextEncode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LTX25PackedEncoderLoader": "LTX-2.5 Packed Text Encoder Loader",
    "LTX25PackedTextEncode": "LTX-2.5 Packed Text Encode",
}

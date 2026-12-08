"""Smoke test for the packed LTX-2.5 text encoder nodes, without starting the ComfyUI server.

    python test_node.py
    python test_node.py --native <ComfyUI gemma4-12b-with-proj-ltx-2.5 .safetensors>

Run it with ComfyUI's Python. --native also encodes with ComfyUI's own LTX-2.5 text encoder and compares.
"""
import argparse
import importlib.util
import os
import subprocess
import sys
import threading
import time

NODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(NODE_DIR)))

import torch

import comfy.model_management
import comfy.sd

POSITIVE = "A blacksmith hammers a glowing horseshoe on an anvil, sparks flying, in a dim forge. Each strike rings loudly."
NEGATIVE = ""


def used_mib():
    return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).split()[0])


class PeakVRAM:
    def __enter__(self):
        self.peak = used_mib()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.poll)
        self.thread.start()
        return self

    def poll(self):
        while not self.done.wait(0.1):
            self.peak = max(self.peak, used_mib())

    def __exit__(self, *exc):
        self.done.set()
        self.thread.join()


def import_package():
    spec = importlib.util.spec_from_file_location("ltx25_packed", os.path.join(NODE_DIR, "__init__.py"), submodule_search_locations=[NODE_DIR])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check(name, conditioning, tokens):
    cond, extra = conditioning[0]
    print(f"{name}: len={len(conditioning)} shape={tuple(cond.shape)} dtype={cond.dtype} device={cond.device}")
    print(f"  min={cond.min().item():.4f} max={cond.max().item():.4f} nan={cond.isnan().sum().item()} inf={cond.isinf().sum().item()}")
    print(f"  dict={ {k: v for k, v in extra.items()} }")
    expected = (1, tokens, 4096 + 2048)
    assert tuple(cond.shape) == expected, f"expected shape {expected}"
    assert cond.dtype == torch.float32, "native LTX-2.5 conditioning is float32"
    assert cond.device == comfy.model_management.intermediate_device()
    assert torch.isfinite(cond).all()
    assert extra == {"pooled_output": None, "unprocessed_ltxav_embeds": True}


def native_conditioning(path, prompts):
    clip = comfy.sd.load_clip(ckpt_paths=[path], clip_type=comfy.sd.CLIPType.LTXV)
    out = [(clip.tokenize(p), clip.encode_from_tokens_scheduled(clip.tokenize(p))) for p in prompts]
    comfy.model_management.unload_all_models()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", help="ComfyUI LTX-2.5 gemma4 text encoder with projection")
    parser.add_argument("--long", action="store_true", help="also encode a prompt longer than 1024 tokens")
    args = parser.parse_args()

    package = import_package()
    print("nodes:", package.NODE_DISPLAY_NAME_MAPPINGS)
    print(f"torch {torch.__version__}, arch list {torch.cuda.get_arch_list()}")

    loader = package.NODE_CLASS_MAPPINGS["LTX25PackedEncoderLoader"]()
    encode = package.NODE_CLASS_MAPPINGS["LTX25PackedTextEncode"]()
    inputs = loader.INPUT_TYPES()["required"]
    defaults = {k: v[1]["default"] for k, v in inputs.items()}

    before = used_mib()
    print(f"VRAM before load: {before} MiB (whole GPU, includes other applications)")
    encoder, = loader.load(**defaults)
    torch.cuda.reset_peak_memory_stats()
    prompts = [POSITIVE, NEGATIVE]
    start = time.perf_counter()
    with PeakVRAM() as vram:
        positive, negative = encode.encode(encoder, *prompts)
    print(f"encode took {time.perf_counter() - start:.1f} s")
    time.sleep(1)
    after = used_mib()
    print(f"VRAM peak: {vram.peak} MiB on the GPU, torch allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    print(f"VRAM after unload: {after} MiB, torch allocated {torch.cuda.memory_allocated() / 2**20:.0f} MiB")
    assert vram.peak < 12 * 1024
    assert encoder.model is None
    assert torch.cuda.memory_allocated() < 64 * 2**20, "the encoder was not freed"

    check("positive", positive, encoder.tokenize(POSITIVE)[1])
    check("negative", negative, encoder.tokenize(NEGATIVE)[1])

    if args.long:
        long_prompt = " ".join([POSITIVE] * 60)
        with PeakVRAM() as vram:
            out, _ = encode.encode(encoder, long_prompt)
        print(f"long prompt VRAM peak: {vram.peak} MiB")
        check("long", out, encoder.tokenize(long_prompt)[1])

    if args.native:
        print("\ncomparing with ComfyUI's native LTX-2.5 text encoder")
        for name, prompt, ours, (tokens, theirs) in zip(("positive", "negative"), prompts, (positive, negative), native_conditioning(args.native, prompts)):
            native_ids = [t for t, _ in tokens["gemma4"][0]]
            assert native_ids == encoder.tokenize(prompt)[0], "token ids differ from ComfyUI"
            a, b = ours[0][0].cpu(), theirs[0][0].cpu()
            print(f"{name}: native shape={tuple(b.shape)} dtype={b.dtype} keys={sorted(theirs[0][1])}")
            assert a.shape == b.shape
            assert sorted(theirs[0][1]) == sorted(ours[0][1])
            for branch, part in (("video", slice(0, 4096)), ("audio", slice(4096, None))):
                x, y = a[..., part], b[..., part]
                cosine = torch.nn.functional.cosine_similarity(x, y, dim=-1).mean().item()
                print(f"  {branch}: cosine={cosine:.5f} relL2={((x - y).norm() / y.norm()).item():.5f}")

    print("\nOK")


if __name__ == "__main__":
    main()

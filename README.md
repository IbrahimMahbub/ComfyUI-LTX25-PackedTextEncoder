# ComfyUI-LTX25-PackedTextEncoder

**Run the LTX-2.5 text encoder on a 12 GB GPU.**

*Custom node by [IbrahimMahbub](https://github.com/IbrahimMahbub)*

LTX-2.5 reads prompts with a Gemma4-12B text encoder that is 26 GB in its original bfloat16 form. These two
ComfyUI nodes run the 4-bit packed version of it (8.46 GB on disk) and output normal LTX-2.5 `CONDITIONING`,
so the rest of your workflow stays the same. The encoder is freed from VRAM before the video model loads.

**Text encoder:** [topabaem/LTX-2.5-Text-Encoder-4bit-8GB](https://huggingface.co/topabaem/LTX-2.5-Text-Encoder-4bit-8GB)
(the packed weights are the work of `topabaem`; this repository only contains the ComfyUI nodes)

## Requirements

- NVIDIA GPU with **12 GB VRAM** or more (tested on an RTX 3060 12 GB). The encoder needs about 9 GB, so 8 GB cards cannot run it.
- A recent ComfyUI with LTX-2.5 support (tested on 0.47.0).
- `transformers` 5.12 or newer (tested on 5.17.0 with torch 2.11.0+cu130).
- About 9 GB of free disk space for the encoder.

## Installation

### 1. Get the node

Open a terminal in `ComfyUI/custom_nodes/` and run:

```
git clone https://github.com/IbrahimMahbub/ComfyUI-LTX25-PackedTextEncoder
```

Or download this repository as a ZIP and extract it to `ComfyUI/custom_nodes/ComfyUI-LTX25-PackedTextEncoder/`.

### 2. Install the Python packages

Use the same Python that runs ComfyUI.

Windows portable or Easy-Install (from the folder that contains `python_embeded`):

```
.\python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-LTX25-PackedTextEncoder\requirements.txt
```

Virtual environment or system Python (activate it first, then from the `ComfyUI` folder):

```
python -m pip install -r custom_nodes/ComfyUI-LTX25-PackedTextEncoder/requirements.txt
```

This may upgrade `transformers`, which other custom nodes can also depend on.

### 3. Download the text encoder

Download **[A3.packed.safetensors](https://huggingface.co/topabaem/LTX-2.5-Text-Encoder-4bit-8GB/resolve/main/A3.packed.safetensors)**
(8.46 GB) and put it in:

```
ComfyUI/models/text_encoders/
```

A subfolder such as `text_encoders/ltx/` also works.

If you skip this step, the node downloads it into your Hugging Face cache the first time it runs.

Two small files from the same repository, `ltx_packed_codec.py` and `encoder-hf/config.json`, are downloaded
automatically on first use. For an offline machine, put them next to the weights:

```
ComfyUI/models/text_encoders/
├── A3.packed.safetensors
├── ltx_packed_codec.py
└── encoder-hf/
    └── config.json
```

### 4. Restart ComfyUI

Both nodes appear under **Add Node → LTX25 → packed text encoder**.

## The other LTX-2.5 models

These nodes replace only the text encoder. You still need the rest of LTX-2.5:

| model | folder in `ComfyUI/models/` |
|---|---|
| LTX-2.5 distilled diffusion model (GGUF or safetensors) | `unet/` for GGUF, `diffusion_models/` for safetensors |
| [ltx-2.5-video-vae-bf16.safetensors](https://huggingface.co/Lightricks/LTX-2.5/resolve/main/vae/ltx-2.5-video-vae-bf16.safetensors) | `vae/` |
| [ltx-2.5-audio-vae-bf16.safetensors](https://huggingface.co/Lightricks/LTX-2.5/resolve/main/vae/ltx-2.5-audio-vae-bf16.safetensors) | `vae/` |
| [ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors](https://huggingface.co/Lightricks/LTX-2.5/resolve/main/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors) (two-pass workflows) | `latent_upscale_models/` |

Accept the license on [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) before downloading from it.
GGUF diffusion models need [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF).

## Adding it to your workflow

Start from a working LTX-2.5 workflow, such as the LTX-2.5 text-to-video template.

1. **Add the loader.** Double-click the canvas, search for `LTX-2.5 Packed Text Encoder Loader`.
2. **Add the encode node.** Search for `LTX-2.5 Packed Text Encode`.
3. **Connect them:** loader `packed_encoder` → encode `packed_encoder`.
4. **Type your prompt** in `positive`, or connect your prompt text node to it. Leave `negative` empty for distilled models.
5. **Replace the old text conditioning.** Connect the encode node's outputs to the `LTXVConditioning` node:
   - `positive` → `LTXVConditioning` `positive`
   - `negative` → `LTXVConditioning` `negative`
6. **Delete the old text encoder nodes:** the CLIP loader and both `CLIPTextEncode` nodes. If the template wraps
   them in a subgraph, open the subgraph first.

```
[Prompt] ──────────────────────────────┐
                                       ▼
[LTX-2.5 Packed Text Encoder Loader] → [LTX-2.5 Packed Text Encode]
                                           │ positive      │ negative
                                           ▼               ▼
                                        [     LTXVConditioning      ]
                                           │               │
                                           ▼               ▼
                                        guider → sampler → VAE decode → save video
```

Nothing after `LTXVConditioning` changes. In a two-pass workflow, both guiders keep using the same
`LTXVConditioning` outputs.

If your workflow uses a second, smaller language model to rewrite (enhance) the prompt, that part is separate:
keep it and connect its text output to `positive`, or remove it and type the prompt directly.

**Image-to-video:** the wiring is the same, and your image guide nodes stay where they are. The node has been
tested with text-to-video workflows.

## Node settings

### LTX-2.5 Packed Text Encoder Loader

| setting | default | meaning |
|---|---|---|
| `repo_id` | `topabaem/LTX-2.5-Text-Encoder-4bit-8GB` | Where missing files are downloaded from. |
| `weights_filename` | `A3.packed.safetensors` | Any `.packed.safetensors` file found in `models/text_encoders/` is listed. |
| `resident` | `true` | Keeps the weights 4-bit in VRAM. **Keep it on for 12–16 GB cards**; off needs about 26 GB of VRAM. |
| `unload_after_encode` | `true` | Frees the encoder before the video model loads. Turn it off only if you have about 10 GB of VRAM to spare, because ComfyUI cannot reclaim it. |

### LTX-2.5 Packed Text Encode

| input | meaning |
|---|---|
| `positive` | Your prompt. |
| `negative` | Optional; empty by default. |

## What to expect

Measured on an RTX 3060 12 GB:

- Encoding takes about 45–50 seconds, mostly loading the weights. ComfyUI reuses the result until you change a prompt.
- GPU memory peaks about 8.6 GB above what was already in use, and returns to it after unloading.
- Compared with ComfyUI's int8 LTX-2.5 encoder, token ids and tensor shapes are identical. The values differ by a
  relative L2 of about 0.06 for a 193-token prompt and 0.11 for a 24-token prompt, so results are close but not identical.

## Troubleshooting

| problem | fix |
|---|---|
| Nodes do not appear | Check the ComfyUI console for an import error, usually a missing package. Repeat step 2. |
| Generation is extremely slow | Close other programs that use the GPU. On Windows, running out of VRAM slows everything down instead of raising an error. |
| Out of memory with `resident` off | Turn `resident` on. |
| "is not the reviewed ltx_packed_codec.py" | Your copy of the codec differs from the version these nodes were written for. Delete it so the correct one is downloaded. |
| "has no kernels for" your GPU | Install a PyTorch build that supports your card; the message names one. |

## How it works

The encode node produces what ComfyUI's own LTX-2.5 text encoder produces: ComfyUI's tokenizer (BOS, left-padded
to 1024 tokens), all 49 hidden-state layers cropped to the real tokens, then the LTX-2.5 video and audio
projections. The output is `[1, tokens, 6144]` float32. The tokenizer and projection weights are inside the
packed file, so no CLIP loader or connector file is needed.

`ltx_packed_codec.py` is Python code downloaded from Hugging Face, so the nodes only run the exact version that
was reviewed (checked by SHA-256). Changing `repo_id` cannot make them run different code.

To test without opening ComfyUI, run this with ComfyUI's Python from the node folder:

```
python test_node.py
```

## Credits

- Custom node: **IbrahimMahbub**
- 4-bit packed text encoder and loader: [topabaem](https://huggingface.co/topabaem/LTX-2.5-Text-Encoder-4bit-8GB)
- LTX-2.5: [Lightricks](https://huggingface.co/Lightricks/LTX-2.5)
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI)

## License

Copyright (C) 2026 IbrahimMahbub

The code in this repository is free software, released under the [GNU General Public License v3.0](LICENSE).
It comes with no warranty.

The license does not cover the model weights or `ltx_packed_codec.py`, which are downloaded from their own
repository. The weights are under the LTX-2.5 community license; read it before using the outputs commercially.

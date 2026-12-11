# LLaVA-OneVision-2.5

[LLaVA-OneVision-2.5-4B-Instruct](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct)
supports text, images, and video. Its vision encoder merges each
3×3 block of 16-pixel patches into one visual token.

## Usage

```bash
vllm serve lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct \
    --trust-remote-code --max-model-len 4096
```

Use `image_url` or `video_url` content in a chat request. See
[Multimodal Inputs](../features/multimodal_inputs.md) for examples.
Increase `--max-model-len` for longer inputs when GPU memory allows.

vLLM selects the model and video loader from the released checkpoint
configuration. The video loader samples up to 8 frames for clips shorter than
10 seconds, up to 16 frames for clips shorter than 30 seconds, and up to 384
frames for longer clips. Use `media_io_kwargs` to set a frame count or sampling
rate. Video timestamps and patch positions use the source frame indices.

## Codec video

To use codec preprocessing with the offline Python API, install
[`codec-video-prep==0.3.2`](https://test.pypi.org/project/codec-video-prep/0.3.2/)
from TestPyPI in a Python 3.11 vLLM environment on Linux x86_64. Make
`ffprobe` available on `PATH`.

```bash
uv pip install --no-deps --default-index https://test.pypi.org/simple/ \
    "codec-video-prep==0.3.2"
```

The command uses the dependencies already installed with vLLM.

The checkpoint processor supplies source patch positions and a point or range
timestamp for each canvas.

```python
from vllm import LLM, SamplingParams
from vllm.model_executor.models.llava_onevision2_5 import prepare_codec_video_input

llm = LLM(
    model="lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct",
    trust_remote_code=True,
    max_model_len=4096,
    allowed_local_media_path="/data/videos",
)
messages = [
    {
        "role": "user",
        "content": [
            {"type": "video"},
            {"type": "text", "text": "What happens in this video?"},
        ],
    }
]
prompt = llm.get_tokenizer().apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
result = llm.generate(
    {
        "prompt": prompt,
        "multi_modal_data": {
            "video": prepare_codec_video_input("/data/videos/clip.mp4"),
        },
    },
    SamplingParams(max_tokens=128),
)
print(result[0].outputs[0].text)
```

To adjust the canvas budget, pass `mm_processor_kwargs` in the input, for example
`{"codec_config": {"target_canvas": 16, "max_pixels": 153664}}`.

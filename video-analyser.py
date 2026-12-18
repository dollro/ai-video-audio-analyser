import modal
import json
from pathlib import Path
from typing import Optional, Dict, Any

# Configure CUDA environment
cuda_version = "12.9.0"
flavor = "devel"
operating_sys = "ubuntu22.04"
tag = f"{cuda_version}-{flavor}-{operating_sys}"

image = (
    modal.Image.from_registry(f"nvidia/cuda:{tag}", add_python="3.12")
    .entrypoint([])
    .apt_install("git", "ffmpeg")
    .uv_pip_install(
        "fastapi[standard]",
        "uvicorn[standard]",
        "pydantic>=2.0",
        "transformers>=5.5.3",
        "accelerate>=0.26.0",
        "bitsandbytes>=0.44.0",
        "qwen-vl-utils>=0.0.14",
        "qwen-omni-utils",
        "audioread",
        "huggingface_hub[hf_transfer]",
        "safetensors",
        "tokenizers",
        "einops",
        "Pillow",
        "numpy",
        "opencv-python-headless",
        "av",
        "decord",
        "requests",
        "tqdm",
        "pyyaml",
        uv_version="0.10.3",
    )
    # Install vLLM last so its exact torch/transformers pins win
    .uv_pip_install("vllm==0.27.1", uv_version="0.10.3")
    .env({
        "HF_XET_HIGH_PERFORMANCE": "1",
        "HF_HOME": "/cache/huggingface",
        # Force spawn (not fork) for vLLM V1 tensor-parallel workers —
        # pynvml calls cuInit() before fork, which breaks CUDA in children.
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    })
)

app = modal.App("qwen-video-analyzer", image=image)

CACHE_DIR = "/cache"
cache_vol = modal.Volume.from_name("qwen3-vl-cache", create_if_missing=True)

# Available model configurations
MODELS = {
    # Qwen2-VL models (for comparison/fallback)
    "qwen2-vl-2b": {
        "id": "Qwen/Qwen2-VL-2B-Instruct",
        "gpu": "A100",
        "memory": 32768,
        "description": "Smallest Qwen2-VL model, good for basic testing",
        "series": "qwen2",
        "tensor_parallel_size": 1,
        "max_model_len": 32768,
    },
    "qwen2-vl-7b": {
        "id": "Qwen/Qwen2-VL-7B-Instruct",
        "gpu": "A100",
        "memory": 49152,
        "description": "Medium Qwen2-VL model",
        "series": "qwen2",
        "tensor_parallel_size": 1,
        "max_model_len": 32768,
    },
    # Qwen3-VL models
    "qwen3-vl-8b": {
        "id": "Qwen/Qwen3-VL-8B-Instruct",
        "gpu": "A100",
        "memory": 65536,
        "description": "Qwen3-VL 8B — balanced speed and quality",
        "series": "qwen3",
        "tensor_parallel_size": 1,
        "max_model_len": 32768,
    },
    "qwen3-vl-235b": {
        "id": "Qwen/Qwen3-VL-235B-A22B-Instruct",
        "gpu": "H100:8",
        "memory": 524288,
        "description": "Qwen3-VL 235B — state-of-the-art visual understanding",
        "series": "qwen3",
        "tensor_parallel_size": 8,
        "max_model_len": 65536,
    },
    # Qwen3.5 — unified multimodal (no separate VL checkpoint), hybrid attention
    "qwen3.5-9b": {
        "id": "Qwen/Qwen3.5-9B",
        "gpu": "A100",
        "memory": 65536,
        "description": "Qwen3.5 9B — unified multimodal, 262K context, long-video tuned",
        "series": "qwen3.5",
        "tensor_parallel_size": 1,
        # 262144 is the model's native context. It is not decoration: the video
        # budget below produces up to ~224k video tokens, which need somewhere to
        # live. Only the 8 full-attention layers of 32 hold a KV cache
        # (num_key_value_heads=4, head_dim=256) => 32 KB/token, so a full 262144
        # window costs ~8.6 GB on top of the 19.3 GB of weights.
        "max_model_len": 262144,
        # Qwen3.5 thinks by default; the chat template ends the prompt inside an
        # open "<think>". Off here so the output contract matches the other VL
        # entries and an A/B against qwen3-vl-8b compares like with like. A
        # thinking variant belongs in its own entry, with max_new_tokens raised
        # to the 32768 upstream recommends -- at 2048 the chain of thought eats
        # the whole budget and the analysis is truncated or never starts.
        "thinking": False,
        # Upstream best practice #5 for long video: the shipped
        # video_preprocessor_config.json is deliberately conservative
        # (longest_edge 25165824 ~ 12k video tokens, tuned for text and stills).
        # 469762048 is the recommended value for hour-scale video (~224k video
        # tokens) and allows a much higher frame rate before frames get scaled
        # down. vLLM 0.27's Qwen3-VL processor honours a "size" override in
        # mm_processor_kwargs (qwen3_vl.py: `if override_size := mm_kwargs.get("size")`).
        "video_size": {"longest_edge": 469762048, "shortest_edge": 4096},
        # Qwen3.5 is a Mamba/attention hybrid. vLLM enables prefix caching by
        # default, which selects mamba_cache_mode "all" -- and the model raises
        # NotImplementedError on exactly that, asking for "align".
        "engine_kwargs": {"mamba_cache_mode": "align"},
        # Upstream "Instruct (or non-thinking) mode for general tasks".
        "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
    },
    # Qwen3-Omni models (Audio + Video understanding)
    "qwen3-omni-30b-thinking": {
        "id": "Qwen/Qwen3-Omni-30B-A3B-Thinking",
        "gpu": "A100-80GB:2",
        "memory": 163840,
        "description": "Qwen3-Omni 30B Thinking — audio+video with reasoning (text output only)",
        "series": "qwen3-omni",
        # This checkpoint emits its own "<think>...</think>" before the answer.
        # Flagged so the reasoning is split into its own field instead of being
        # glued to the front of "analysis".
        "thinking": True,
        "tensor_parallel_size": 2,
        "max_model_len": 32768,
    },
    "qwen3-omni-30b-instruct": {
        "id": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        "gpu": "A100-80GB:2",
        "memory": 163840,
        "description": "Qwen3-Omni 30B Instruct — audio+video understanding",
        "series": "qwen3-omni",
        "tensor_parallel_size": 2,
        "max_model_len": 32768,
    },
}


def split_reasoning(text: str) -> tuple[str, Optional[str]]:
    """Split a raw model response into (answer, reasoning).

    Thinking checkpoints emit their chain of thought as "<think>...</think>"
    ahead of the answer. Qwen3.5's chat template pre-opens that block, so the
    opening tag is part of the *prompt* and never appears in the output -- only
    the closing tag does. Splitting on "</think>" alone therefore handles both
    shapes: Qwen3-Omni-Thinking, which writes both tags itself, and Qwen3.5,
    which writes only the closing one.

    Returns (answer, reasoning); reasoning is None when the model did not think.
    """
    if "</think>" not in text:
        return text.strip(), None
    reasoning, _, answer = text.partition("</think>")
    return answer.strip(), reasoning.replace("<think>", "").strip() or None


def thinking_kwargs(model_default: Optional[bool], override: Optional[bool] = None) -> Dict[str, Any]:
    """Chat-template kwargs for the thinking switch.

    Returns {} for checkpoints that have no switch (model_default is None), so a
    template that would ignore the kwarg never sees it. `override` is the
    per-call wish; None means "whatever this model's entry says".
    """
    if model_default is None:
        return {}
    return {"enable_thinking": bool(model_default if override is None else override)}


def resolve_sampling(model_config: Dict[str, Any], **overrides) -> Dict[str, Any]:
    """Merge caller-supplied sampling parameters over a model's recommendations.

    Every value is optional at the call site: None means "use whatever this
    model's card recommends", so a new entry can carry its own defaults without
    each caller having to know them. Keys the model does not pin fall back to
    the values these parameters defaulted to before per-model sampling existed.
    """
    resolved = {"temperature": 0.7, "top_p": 0.9, "top_k": None, "presence_penalty": None}
    resolved.update(model_config.get("sampling", {}))
    resolved.update({k: v for k, v in overrides.items() if v is not None})
    return {k: v for k, v in resolved.items() if v is not None}


@app.function(gpu="L4", timeout=600)
def verify_env():
    """Assert the image resolved to the intended inference stack.

    Cheap gate before any expensive GPU smoke test — a resolution mistake in the
    image definition surfaces here in a couple of minutes instead of on an A100.
    """
    import torch
    import transformers
    import vllm
    from packaging.version import Version

    versions = {
        "vllm": vllm.__version__,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
    }
    for name, value in versions.items():
        print(f"{name}: {value}")

    assert Version(vllm.__version__) >= Version("0.27.1"), versions
    assert Version(torch.__version__.split("+")[0]) >= Version("2.13.0"), versions
    assert Version(transformers.__version__) >= Version("5.5.3"), versions
    assert torch.cuda.is_available(), "CUDA not available in container"

    # The multimodal helpers are imported inside the analyzer methods; confirm
    # here that they still import against the resolved transformers version.
    from qwen_omni_utils import process_mm_info  # noqa: F401
    from qwen_vl_utils import process_vision_info  # noqa: F401

    # Every architecture MODELS depends on must be in the resolved vLLM's
    # registry. Qwen3.5's model card claims "vLLM from the main branch of the
    # open-source repository is required"; that is launch-time boilerplate --
    # Qwen3_5ForConditionalGeneration is in the 0.27.1 registry, mapped to the
    # same Qwen3VLMultiModalProcessor as Qwen3-VL. Assert it rather than trust
    # either claim: a wrong pin then fails on an L4 in minutes instead of on an
    # A100 after a 20 GB weight download.
    from vllm.model_executor.models.registry import ModelRegistry

    required_archs = [
        "Qwen2VLForConditionalGeneration",
        "Qwen3VLForConditionalGeneration",
        "Qwen3OmniMoeForConditionalGeneration",
        "Qwen3_5ForConditionalGeneration",
    ]
    supported = set(ModelRegistry.get_supported_archs())
    missing = [arch for arch in required_archs if arch not in supported]
    assert not missing, f"architectures missing from the vLLM registry: {missing}"
    print(f"vLLM registry OK ({len(required_archs)} architectures)")

    print("environment OK")


hf_secret = modal.Secret.from_dotenv()


@app.cls(
    gpu="A100",
    volumes={CACHE_DIR: cache_vol},
    secrets=[hf_secret],
    max_containers=1,
    scaledown_window=600,
    timeout=3600,
    memory=65536,
)
class QwenVLAnalyzer:
    """Visual-only video analyzer using Qwen2-VL or Qwen3-VL models via vLLM."""

    model_name: str = modal.parameter(default="qwen3-vl-8b")

    @modal.enter()
    def setup(self):
        from vllm import LLM
        from transformers import AutoProcessor

        if self.model_name not in MODELS:
            raise ValueError(f"Model {self.model_name} not found. Available: {list(MODELS.keys())}")

        model_config = MODELS[self.model_name]
        self.model_id = model_config["id"]
        self.series = model_config["series"]
        self.model_config = model_config
        # None when the checkpoint has no thinking switch at all (Qwen2/Qwen3-VL).
        self.thinking = model_config.get("thinking")

        print(f"Loading model: {self.model_id} ({model_config['description']})")

        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            cache_dir=CACHE_DIR,
            trust_remote_code=True,
        )

        tp = model_config.get("tensor_parallel_size", 1)
        self.llm = LLM(
            model=self.model_id,
            download_dir=CACHE_DIR,
            trust_remote_code=True,
            gpu_memory_utilization=0.95,
            tensor_parallel_size=tp,
            limit_mm_per_prompt={"image": 3, "video": 3},
            max_num_seqs=8,
            max_model_len=model_config.get("max_model_len", 32768),
            dtype="bfloat16",
            mm_encoder_tp_mode="data",
            enable_expert_parallel=tp > 1,
            enforce_eager=True,
            # Per-model engine settings that only apply to some architectures --
            # Qwen3.5 needs mamba_cache_mode="align" because the model rejects
            # the "all" mode vLLM selects by default when prefix caching is on.
            **model_config.get("engine_kwargs", {}),
        )
        print(f"vLLM engine ready (tp={tp})")

    @modal.method()
    def analyze_video(
        self,
        video_url: str,
        prompt: str = "Describe this video in detail.",
        max_pixels: int = 360 * 420,
        fps: float = 1.0,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        presence_penalty: Optional[float] = None,
        temporal_mode: bool = False,
        thinking: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Analyze a video from a public URL.

        Args:
            video_url: Public URL of the video to analyze.
            prompt: Instruction for the model.
            max_pixels: Maximum pixels per frame (controls resolution vs speed).
            fps: Frames per second to sample from the video.
            max_new_tokens: Maximum tokens to generate; None uses the model's own
                recommendation (see the "sampling" key in MODELS).
            temperature: Sampling temperature; None uses the model's recommendation.
            top_p: Top-p sampling parameter; None uses the model's recommendation.
            top_k: Top-k sampling parameter; None uses the model's recommendation.
            presence_penalty: Repetition control; None uses the model's recommendation.
            temporal_mode: Enhance prompt to request timestamps for major events.
            thinking: Run in thinking mode. None uses the model's default. Only
                Qwen3.5 has this switch; it is ignored for checkpoints without one.
        """
        import requests
        import tempfile
        import cv2
        from urllib.parse import urlparse
        from vllm import SamplingParams
        from qwen_vl_utils import process_vision_info

        print(f"Downloading video from: {video_url}")
        response = requests.get(video_url, stream=True, timeout=30)
        response.raise_for_status()

        filename = Path(urlparse(video_url).path).name or "video.mp4"
        tmp_dir = tempfile.mkdtemp()
        video_path = str(Path(tmp_dir) / filename)
        with open(video_path, "wb") as tmp_file:
            for chunk in response.iter_content(chunk_size=8192):
                tmp_file.write(chunk)

        try:
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            duration = total_frames / video_fps if video_fps > 0 else 0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()

            print(f"Video: {width}x{height}, {total_frames} frames, {video_fps:.2f} fps, {duration:.2f}s")

            if temporal_mode:
                minutes = int(duration // 60)
                seconds = int(duration % 60)
                duration_str = f"{minutes}:{seconds:02d}" if minutes > 0 else f"{seconds}s"
                final_prompt = (
                    f"{prompt}\n\nThis is a {duration_str} ({duration:.1f}s) video. "
                    "Provide timestamps (MM:SS or SS format) for major events, "
                    "scene changes, or significant actions."
                )
                print("Temporal mode: enhanced prompt with duration context")
            else:
                final_prompt = prompt

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": video_path, "max_pixels": max_pixels, "fps": fps},
                        {"type": "text", "text": final_prompt},
                    ],
                }
            ]

            # vLLM 0.27's parser sets video_needs_metadata=True for Qwen3-VL, so
            # multi_modal_data["video"] entries must be (frames, metadata) tuples, not
            # bare frame arrays -- Qwen2-VL has no such requirement. qwen-vl-utils
            # 0.0.14 draws that exact line: return_video_metadata=True switches video
            # entries to (frames, metadata) tuples AND stops putting "fps" in
            # video_kwargs (fps moves inside each video's metadata instead); leaving it
            # False is the library's own "BC for qwen2.5vl" branch, which is the shape
            # already verified working end-to-end for Qwen2-VL. So request metadata
            # only for the series that need it. Qwen3.5 belongs here too: it reuses
            # Qwen3-VL's processor wholesale (preprocessor_config.json declares
            # "processor_class": "Qwen3VLProcessor", same patch_size 16 /
            # temporal_patch_size 2 / merge_size 2), and vLLM 0.27 lists qwen3_5
            # alongside qwen3_vl in MODELS_NEED_VIDEO_METADATA.
            use_video_metadata = self.series in ("qwen3", "qwen3.5")

            # Qwen3.5 thinks by default: its template ends the prompt with an OPEN
            # "<think>\n", so without this the model spends its token budget
            # reasoning and the analysis is truncated or never begins. Checkpoints
            # without the switch get no kwarg at all rather than a silently
            # ignored one.
            use_thinking = thinking if thinking is not None else self.thinking
            template_kwargs = thinking_kwargs(self.thinking, thinking)
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, **template_kwargs
            )
            image_inputs, video_inputs, video_kwargs = process_vision_info(
                messages,
                return_video_kwargs=True,
                return_video_metadata=use_video_metadata,
            )

            if use_video_metadata:
                # Each video_inputs entry is (frames, metadata); len() on the tuple
                # itself would be 2, not the frame count, so unpack before counting.
                # metadata["total_num_frames"] describes the SOURCE video, not the
                # sampling result -- len(frames) is the actual number of frames handed
                # to the model, matching what the qwen2 branch below reports.
                frames, _video_meta = video_inputs[0] if video_inputs else (None, None)
                frames_sampled = len(frames) if frames is not None else 0
            else:
                frames_sampled = len(video_inputs[0]) if video_inputs else 0
            print(f"Sampled {frames_sampled} frames at {fps} fps")

            mm_data = {}
            if video_inputs:
                mm_data["video"] = video_inputs
            if image_inputs:
                mm_data["image"] = image_inputs

            # On the qwen2 (BC) path, qwen-vl-utils returns "fps" as a per-video list
            # (e.g. [0.996]) since it supports batches of videos with independent
            # sampling rates. transformers 4.x accepted that list verbatim in
            # VideosKwargs, but transformers 5.x validates processor kwargs with
            # huggingface_hub strict dataclasses, which require fps to be
            # int | float | None and rejects the list with
            # StrictDataclassFieldValidationError. This path always processes exactly
            # one video, so unwrap a single-element list to the scalar the processor
            # needs; leave empty/multi-video lists untouched rather than guessing. On
            # the qwen3 (use_video_metadata) path video_kwargs never has an "fps" key
            # at all -- it travels inside each video's metadata instead -- so this
            # block is simply a no-op there, not dead code left over from the qwen2 fix.
            mm_processor_kwargs = dict(video_kwargs)
            kwargs_fps = mm_processor_kwargs.get("fps")
            if isinstance(kwargs_fps, list) and len(kwargs_fps) == 1:
                mm_processor_kwargs["fps"] = kwargs_fps[0]

            # The shipped video_preprocessor_config.json caps the TOTAL video
            # budget (longest_edge is pixels across all frames, not per frame) at
            # a value tuned for stills. Left alone it silently scales long videos
            # down. qwen-vl-utils never puts "size", "min_pixels" or "max_pixels"
            # into video_kwargs -- it returns only do_sample_frames and, on the
            # qwen2 path, fps -- so nothing here overwrites the override.
            video_size = self.model_config.get("video_size")
            if video_size:
                mm_processor_kwargs["size"] = video_size

            vllm_input = {
                "prompt": text,
                "multi_modal_data": mm_data,
                "mm_processor_kwargs": mm_processor_kwargs,
            }

            sampling = resolve_sampling(
                self.model_config,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                presence_penalty=presence_penalty,
            )
            max_tokens = (
                max_new_tokens
                if max_new_tokens is not None
                else self.model_config.get("sampling", {}).get("max_new_tokens", 2048)
            )
            sampling_params = SamplingParams(max_tokens=max_tokens, **sampling)

            print(f"Generating analysis (thinking={bool(use_thinking)})...")
            outputs = self.llm.generate([vllm_input], sampling_params=sampling_params)
            analysis, reasoning = split_reasoning(outputs[0].outputs[0].text)
            if reasoning:
                print(f"Reasoning: {len(reasoning)} chars (returned separately)")

            return {
                "prompt": prompt,
                "video_url": video_url,
                "analysis": analysis,
                "reasoning": reasoning,
                "video_metadata": {
                    "resolution": f"{width}x{height}",
                    "total_frames": total_frames,
                    "fps": video_fps,
                    "duration_seconds": duration,
                    "processing_fps": fps,
                    "frames_sampled": frames_sampled,
                    "max_pixels": max_pixels,
                },
                "generation_config": {
                    "max_new_tokens": max_tokens,
                    "thinking": bool(use_thinking),
                    **sampling,
                },
                "model": self.model_id,
                "model_series": self.series,
            }

        finally:
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)


@app.cls(
    gpu="A100-80GB:2",
    volumes={CACHE_DIR: cache_vol},
    secrets=[hf_secret],
    max_containers=1,
    scaledown_window=600,
    timeout=3600,
    memory=163840,
)
class QwenOmniAnalyzer:
    """Audio + Video analyzer using Qwen3-Omni models via vLLM with tensor parallelism."""

    model_name: str = modal.parameter(default="qwen3-omni-30b-instruct")

    @modal.enter()
    def setup(self):
        from vllm import LLM
        from transformers import AutoProcessor

        if self.model_name not in MODELS:
            raise ValueError(f"Model {self.model_name} not found. Available: {list(MODELS.keys())}")

        model_config = MODELS[self.model_name]
        self.model_id = model_config["id"]
        self.series = model_config["series"]
        self.model_config = model_config
        # None when the checkpoint has no thinking switch at all (Qwen2/Qwen3-VL).
        self.thinking = model_config.get("thinking")

        print(f"Loading model: {self.model_id} ({model_config['description']})")

        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            cache_dir=CACHE_DIR,
            trust_remote_code=True,
        )

        tp = model_config.get("tensor_parallel_size", 2)
        self.llm = LLM(
            model=self.model_id,
            download_dir=CACHE_DIR,
            trust_remote_code=True,
            gpu_memory_utilization=0.95,
            tensor_parallel_size=tp,
            limit_mm_per_prompt={"image": 3, "video": 3, "audio": 3},
            max_num_seqs=8,
            max_model_len=model_config.get("max_model_len", 32768),
            seed=1234,
            dtype="bfloat16",
            enforce_eager=True,
        )
        print(f"vLLM engine ready (tp={tp})")

    def _extract_video_chunk(self, input_path: str, start_time: float, end_time: float, output_path: str) -> None:
        """Extract a video segment using ffmpeg (stream copy, no re-encoding)."""
        import subprocess

        cmd = [
            "ffmpeg", "-y",
            "-ss", str(start_time),
            "-i", input_path,
            "-t", str(end_time - start_time),
            "-c", "copy",
            "-avoid_negative_ts", "1",
            output_path,
        ]
        subprocess.run(cmd, check=True, capture_output=True)

    def _extract_audio_wav(
        self,
        source_path: str,
        out_path: str,
        start: Optional[float] = None,
        duration: Optional[float] = None,
        context: str = "",
    ) -> Optional[str]:
        """Extract a 16 kHz mono PCM WAV audio track from a media file via ffmpeg.

        librosa/soundfile (used by qwen_omni_utils.process_mm_info) can't decode
        compressed containers like .mp4 directly — modern librosa dropped the
        audioread/ffmpeg fallback that used to paper over this. So audio must be
        extracted to a raw WAV file before being passed as a standalone "audio"
        content item.

        Args:
            source_path: Media file to extract audio from.
            out_path: Where to write the extracted WAV.
            start: Optional start offset in seconds (ffmpeg -ss).
            duration: Optional duration in seconds (ffmpeg -t).
            context: Extra text appended to the warning message on failure,
                e.g. " for chunk 30s–60s".

        Returns the output path, or None if ffmpeg fails (a warning is logged).
        """
        import subprocess

        cmd = ["ffmpeg", "-y"]
        if start is not None:
            cmd += ["-ss", str(start)]
        cmd += ["-i", source_path]
        if duration is not None:
            cmd += ["-t", str(duration)]
        cmd += ["-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", out_path]

        result = subprocess.run(cmd, capture_output=True)
        if result.returncode != 0:
            print(f"Warning: audio extraction failed{context}: "
                  f"{result.stderr.decode()[-300:]}")
            return None
        return out_path

    def _prepare_chunk_input(
        self,
        video_path: str,
        chunk_start: float,
        chunk_end: float,
        prompt: str,
        max_pixels: int,
        fps: float,
        use_audio_in_video: bool,
        original_video_path: str = "",
        thinking: Optional[bool] = None,
    ) -> tuple:
        """Prepare a vLLM input dict for a single video chunk.

        Returns (vllm_input_dict, time_range_str).
        """
        from qwen_omni_utils import process_mm_info

        start_min, start_sec = int(chunk_start // 60), int(chunk_start % 60)
        end_min, end_sec = int(chunk_end // 60), int(chunk_end % 60)
        time_range = f"{start_min}:{start_sec:02d} – {end_min}:{end_sec:02d}"

        chunk_prompt = (
            f"{prompt}\n\nAnalyze this segment ({time_range}) and provide timestamps "
            "relative to the overall video timeline."
        )

        # Extract audio to .wav from the original video (chunks may lack audio streams)
        audio_path = None
        if use_audio_in_video:
            audio_src = original_video_path or video_path
            audio_path = self._extract_audio_wav(
                audio_src,
                video_path.rsplit(".", 1)[0] + ".wav",
                start=chunk_start,
                duration=chunk_end - chunk_start,
                context=f" for chunk {chunk_start:.0f}s–{chunk_end:.0f}s",
            )

        content = [
            {"type": "video", "video": video_path, "max_pixels": max_pixels, "fps": fps},
        ]
        if audio_path:
            content.append({"type": "audio", "audio": audio_path})
        content.append({"type": "text", "text": chunk_prompt})

        messages = [{"role": "user", "content": content}]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            **thinking_kwargs(self.thinking, thinking),
        )
        audios, images, videos = process_mm_info(messages, use_audio_in_video=False)

        mm_data = {}
        if videos:
            mm_data["video"] = videos
        if images:
            mm_data["image"] = images
        if audios:
            mm_data["audio"] = audios

        vllm_input = {
            "prompt": text,
            "multi_modal_data": mm_data,
        }

        return vllm_input, time_range

    @modal.method()
    def analyze_video(
        self,
        video_url: str,
        prompt: str = "Describe this video in detail.",
        max_pixels: int = 360 * 420,
        fps: float = 1.0,
        max_new_tokens: int = 2048,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        temporal_mode: bool = True,
        use_audio_in_video: bool = True,
        enable_chunking: bool = True,
        chunk_duration: int = 30,
        min_duration_for_chunking: int = 120,
        thinking: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Analyze a video (with audio) from a public URL using Qwen3-Omni.

        Args:
            video_url: Public URL of the video to analyze.
            prompt: Instruction for the model.
            max_pixels: Maximum pixels per frame.
            fps: Frames per second to sample.
            max_new_tokens: Maximum tokens to generate.
            temperature: Sampling temperature (default 0.6 per upstream recommendation).
            top_p: Top-p sampling parameter (default 0.95 per upstream recommendation).
            top_k: Top-k sampling parameter (default 20 per upstream recommendation).
            temporal_mode: Enhance prompt to request timestamps.
            use_audio_in_video: Extract and process audio track from video.
            enable_chunking: Split long videos into chunks to avoid OOM.
            chunk_duration: Duration of each chunk in seconds.
            min_duration_for_chunking: Videos longer than this are chunked.
            thinking: Run in thinking mode. None uses the model's default; only
                the Thinking checkpoint has a switch, Instruct ignores it.
        """
        import requests
        import tempfile
        import cv2
        import math
        from urllib.parse import urlparse
        from vllm import SamplingParams
        from qwen_omni_utils import process_mm_info

        print(f"Downloading video from: {video_url}")
        response = requests.get(video_url, stream=True, timeout=30)
        response.raise_for_status()

        filename = Path(urlparse(video_url).path).name or "video.mp4"
        tmp_dir = tempfile.mkdtemp()
        video_path = str(Path(tmp_dir) / filename)
        with open(video_path, "wb") as tmp_file:
            for chunk in response.iter_content(chunk_size=8192):
                tmp_file.write(chunk)

        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_new_tokens,
        )

        try:
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            duration = total_frames / video_fps if video_fps > 0 else 0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()

            print(f"Video: {width}x{height}, {total_frames} frames, {video_fps:.2f} fps, {duration:.2f}s")

            # Probe for audio streams — skip audio processing if none exist
            if use_audio_in_video:
                import subprocess
                probe = subprocess.run(
                    ["ffprobe", "-v", "error", "-select_streams", "a",
                     "-show_entries", "stream=codec_type", "-of", "csv=p=0", video_path],
                    capture_output=True, text=True,
                )
                if not probe.stdout.strip():
                    print("Audio: No audio stream found in video, disabling audio processing")
                    use_audio_in_video = False
                else:
                    print("Audio: Enabled (audio stream detected)")
            else:
                print("Audio: Disabled")

            use_chunking = enable_chunking and duration > min_duration_for_chunking

            if use_chunking:
                num_chunks = math.ceil(duration / chunk_duration)
                print(f"\nChunked processing: {num_chunks} chunks of {chunk_duration}s each")

                # Phase 1: Extract all chunks with ffmpeg.
                # Chunks live inside tmp_dir (in their own subdirectory, so they
                # can never collide with the downloaded video) — the finally
                # block's rmtree is what actually cleans them up, including the
                # sidecar .wav files _prepare_chunk_input writes next to them.
                chunks_dir = Path(tmp_dir) / "chunks"
                chunks_dir.mkdir(exist_ok=True)
                chunk_paths = []
                for i in range(num_chunks):
                    chunk_start = i * chunk_duration
                    chunk_end = min((i + 1) * chunk_duration, duration)
                    chunk_path = str(chunks_dir / f"chunk_{i}.mp4")
                    print(f"Extracting chunk {i+1}/{num_chunks} ({chunk_start:.1f}s – {chunk_end:.1f}s)")
                    self._extract_video_chunk(video_path, chunk_start, chunk_end, chunk_path)
                    chunk_paths.append((chunk_path, chunk_start, chunk_end))

                # Phase 2: Prepare vLLM inputs for each chunk
                vllm_inputs = []
                time_ranges = []
                for chunk_path, chunk_start, chunk_end in chunk_paths:
                    vllm_input, time_range = self._prepare_chunk_input(
                        chunk_path, chunk_start, chunk_end, prompt,
                        max_pixels, fps, use_audio_in_video,
                        original_video_path=video_path,
                        thinking=thinking,
                    )
                    vllm_inputs.append(vllm_input)
                    time_ranges.append(time_range)

                # Phase 3: Batch inference — vLLM processes all chunks concurrently
                print(f"\nBatch generating {num_chunks} chunks...")
                outputs = self.llm.generate(vllm_inputs, sampling_params=sampling_params)

                # Collect results
                chunk_results = []
                for i, (output, (_, chunk_start, chunk_end)) in enumerate(zip(outputs, chunk_paths)):
                    chunk_analysis, chunk_reasoning = split_reasoning(output.outputs[0].text)
                    chunk_results.append({
                        "start_time": chunk_start,
                        "end_time": chunk_end,
                        "time_range": time_ranges[i],
                        "analysis": chunk_analysis,
                        "reasoning": chunk_reasoning,
                    })
                    print(f"Chunk {i+1}/{num_chunks} complete")

                combined_analysis = f"=== VIDEO ANALYSIS ({duration:.1f}s, {num_chunks} chunks) ===\n\n"
                for i, r in enumerate(chunk_results):
                    combined_analysis += f"\n### Segment {i+1}: {r['time_range']}\n\n{r['analysis']}\n\n{'—'*60}\n"

                return {
                    "prompt": prompt,
                    "video_url": video_url,
                    "analysis": combined_analysis,
                    "chunked": True,
                    "num_chunks": num_chunks,
                    "chunk_duration": chunk_duration,
                    "chunks": chunk_results,
                    "video_metadata": {
                        "resolution": f"{width}x{height}",
                        "total_frames": total_frames,
                        "fps": video_fps,
                        "duration_seconds": duration,
                        "processing_fps": fps,
                        "max_pixels": max_pixels,
                        "audio_enabled": use_audio_in_video,
                    },
                    "generation_config": {
                        "max_new_tokens": max_new_tokens,
                        "temperature": temperature,
                        "top_p": top_p,
                        "top_k": top_k,
                    },
                    "model": self.model_id,
                    "model_series": self.series,
                }

            else:
                # Single-pass for short videos
                if temporal_mode:
                    minutes = int(duration // 60)
                    seconds = int(duration % 60)
                    duration_str = f"{minutes}:{seconds:02d}" if minutes > 0 else f"{seconds}s"
                    final_prompt = (
                        f"{prompt}\n\nThis is a {duration_str} ({duration:.1f}s) video. "
                        "Please provide timestamps (MM:SS or SS format) for major events."
                    )
                else:
                    final_prompt = prompt

                content = [
                    {"type": "video", "video": video_path, "max_pixels": max_pixels, "fps": fps},
                ]
                if use_audio_in_video:
                    # librosa/soundfile can't decode the .mp4 container directly —
                    # extract to WAV first (see _extract_audio_wav).
                    audio_path = self._extract_audio_wav(
                        video_path, str(Path(tmp_dir) / "audio.wav"),
                    )
                    if audio_path:
                        content.append({"type": "audio", "audio": audio_path})
                content.append({"type": "text", "text": final_prompt})

                messages = [{"role": "user", "content": content}]

                text = self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                    **thinking_kwargs(self.thinking, thinking),
                )
                audios, images, videos = process_mm_info(messages, use_audio_in_video=False)

                frames_sampled = len(videos[0]) if videos else 0
                has_audio = audios is not None and len(audios) > 0
                print(f"Sampled {frames_sampled} frames | Audio extracted: {has_audio}")

                mm_data = {}
                if videos:
                    mm_data["video"] = videos
                if images:
                    mm_data["image"] = images
                if audios:
                    mm_data["audio"] = audios

                vllm_input = {
                    "prompt": text,
                    "multi_modal_data": mm_data,
                }

                print("Generating analysis...")
                outputs = self.llm.generate([vllm_input], sampling_params=sampling_params)
                output_text, reasoning = split_reasoning(outputs[0].outputs[0].text)

                return {
                    "prompt": prompt,
                    "video_url": video_url,
                    "analysis": output_text,
                    "reasoning": reasoning,
                    "chunked": False,
                    "video_metadata": {
                        "resolution": f"{width}x{height}",
                        "total_frames": total_frames,
                        "fps": video_fps,
                        "duration_seconds": duration,
                        "processing_fps": fps,
                        "frames_sampled": frames_sampled,
                        "max_pixels": max_pixels,
                        "audio_enabled": use_audio_in_video,
                        "audio_extracted": has_audio,
                    },
                    "generation_config": {
                        "max_new_tokens": max_new_tokens,
                        "temperature": temperature,
                        "top_p": top_p,
                        "top_k": top_k,
                    },
                    "model": self.model_id,
                    "model_series": self.series,
                }

        finally:
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)


@app.local_entrypoint()
def main(
    video_url: str = "",
    prompt: Optional[str] = None,
    model: str = "qwen3-vl-8b",
    fps: float = 1.0,
    max_pixels: int = 360 * 420,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    thinking: Optional[bool] = None,
):
    """Run video analysis from the command line.

    Examples:
        # Visual analysis with Qwen3-VL
        modal run video-analyser.py --video-url "https://example.com/video.mp4"

        # Audio + visual with Qwen3-Omni (uses 2x A100-80GB with tensor parallelism)
        modal run video-analyser.py --model qwen3-omni-30b-instruct --video-url "https://example.com/video.mp4"

        # Custom prompt
        modal run video-analyser.py \\
          --model qwen3-omni-30b-thinking \\
          --video-url "https://example.com/video.mp4" \\
          --prompt "Describe what you see and hear in detail" \\
          --fps 2.0
    """
    if not video_url:
        raise ValueError("--video-url is required. Pass a public URL to a video file.")

    if prompt is None:
        prompt = (
            "Transcribe and describe this video moment by moment in chronological order.\n\n"
            "Rules:\n"
            "- Transcribe ALL speech verbatim in quotation marks. Never paraphrase or say 'the person speaks'.\n"
            "- Describe visible actions, scenes, text on screen, and sound effects.\n"
            "- Cover every segment — do not skip or merge time ranges.\n"
            "- Do NOT summarize. Do NOT add conclusions, opinions, or an overview section.\n"
            "- Output ONLY the entries, nothing else."
        )

    if model not in MODELS:
        raise ValueError(f"Unknown model: {model}. Available: {list(MODELS.keys())}")

    model_config = MODELS[model]

    print("\n" + "=" * 70)
    print("QWEN VIDEO ANALYZER")
    print("=" * 70)
    print(f"Model    : {model}")
    print(f"Config   : {model_config['description']}")
    print(f"GPU      : {model_config['gpu']}")
    print(f"Memory   : {model_config['memory'] / 1024:.1f} GB")
    print(f"Series   : {model_config['series'].upper()}")
    if model_config.get("thinking") is not None:
        mode = model_config["thinking"] if thinking is None else thinking
        print(f"Thinking : {'ON' if mode else 'OFF'}")
    print("=" * 70 + "\n")

    # Guard: QwenVLAnalyzer is hardcoded to single A100; multi-GPU VL models need their own class
    if model_config["series"] != "qwen3-omni" and model_config.get("tensor_parallel_size", 1) > 1:
        raise ValueError(
            f"Model {model} requires {model_config['gpu']} (tp={model_config['tensor_parallel_size']}), "
            f"but QwenVLAnalyzer only supports single-GPU models. "
            f"Multi-GPU VL support is not yet implemented."
        )

    if model_config["series"] == "qwen3-omni":
        analyzer = QwenOmniAnalyzer(model_name=model)
        result = analyzer.analyze_video.remote(
            video_url=video_url,
            prompt=prompt,
            fps=fps,
            max_pixels=max_pixels,
            temperature=temperature if temperature is not None else 0.6,
            top_p=top_p if top_p is not None else 0.95,
            use_audio_in_video=True,
            thinking=thinking,
        )
    else:
        analyzer = QwenVLAnalyzer(model_name=model)
        result = analyzer.analyze_video.remote(
            video_url=video_url,
            prompt=prompt,
            fps=fps,
            max_pixels=max_pixels,
            temperature=temperature,
            top_p=top_p,
            thinking=thinking,
        )

    output_file = f"video_analysis_{model}.json"
    with open(output_file, "w") as f:
        json.dump(result, f, indent=2)

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    print(f"Model    : {result['model']} ({result['model_series'].upper()})")
    print(f"Video    : {result['video_url']}")
    print(f"Duration : {result['video_metadata']['duration_seconds']:.2f}s")
    print(f"Mode     : {'CHUNKED (' + str(result['num_chunks']) + ' chunks)' if result.get('chunked') else 'SINGLE PASS'}")
    print(f"\nPrompt: {result['prompt']}\n")
    if result.get("reasoning"):
        print(f"Reasoning: {len(result['reasoning'])} chars (in {output_file}, "
              f"field 'reasoning')")
    print("Analysis:")
    print("-" * 70)
    print(result["analysis"])
    print("-" * 70)
    print(f"\nFull results saved to: {output_file}")


@app.function(timeout=3600)
@modal.asgi_app()
def fastapi_app():
    """FastAPI web endpoint for the video analyzer."""
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    class VideoAnalysisRequest(BaseModel):
        video_url: str
        prompt: str = "Describe this video in detail."
        model: str = "qwen3-vl-8b"
        fps: float = 1.0
        max_pixels: int = 360 * 420
        # None => use the model entry's own recommended sampling.
        temperature: Optional[float] = None
        top_p: Optional[float] = None
        temporal_mode: bool = True
        thinking: Optional[bool] = None

    web_app = FastAPI(
        title="Qwen Video Analyzer",
        description="Analyze videos using Qwen2-VL, Qwen3-VL, and Qwen3-Omni models",
        version="1.0.0",
    )

    @web_app.get("/")
    async def root():
        return {
            "message": "Qwen Video Analyzer API",
            "available_models": list(MODELS.keys()),
            "model_categories": {
                "qwen2_vl": [k for k, v in MODELS.items() if v["series"] == "qwen2"],
                "qwen3_vl": [k for k, v in MODELS.items() if v["series"] == "qwen3"],
                "qwen3_5": [k for k, v in MODELS.items() if v["series"] == "qwen3.5"],
                "qwen3_omni": [k for k, v in MODELS.items() if v["series"] == "qwen3-omni"],
            },
            "endpoints": {"POST /analyze": "Analyze a video", "GET /models": "List models", "GET /health": "Health check"},
        }

    @web_app.get("/models")
    async def list_models():
        return {
            "models": {
                name: {
                    "id": cfg["id"],
                    "description": cfg["description"],
                    "series": cfg["series"],
                    "gpu": cfg["gpu"],
                    "max_model_len": cfg.get("max_model_len", 32768),
                    "thinking": cfg.get("thinking"),
                }
                for name, cfg in MODELS.items()
            }
        }

    @web_app.get("/health")
    async def health_check():
        return {"status": "healthy", "available_models": list(MODELS.keys())}

    @web_app.post("/analyze")
    async def analyze_video_endpoint(request: VideoAnalysisRequest):
        if request.model not in MODELS:
            raise HTTPException(status_code=400, detail=f"Unknown model: {request.model}. Available: {list(MODELS.keys())}")
        try:
            cfg = MODELS[request.model]
            if cfg["series"] != "qwen3-omni" and cfg.get("tensor_parallel_size", 1) > 1:
                raise HTTPException(
                    status_code=400,
                    detail=f"Model {request.model} requires multi-GPU ({cfg['gpu']}), not yet supported for VL models.",
                )
            if cfg["series"] == "qwen3-omni":
                analyzer = QwenOmniAnalyzer(model_name=request.model)
                return analyzer.analyze_video.remote(
                    video_url=request.video_url,
                    prompt=request.prompt,
                    fps=request.fps,
                    max_pixels=request.max_pixels,
                    temperature=request.temperature if request.temperature is not None else 0.6,
                    top_p=request.top_p if request.top_p is not None else 0.95,
                    temporal_mode=request.temporal_mode,
                    use_audio_in_video=True,
                    thinking=request.thinking,
                )
            else:
                analyzer = QwenVLAnalyzer(model_name=request.model)
                return analyzer.analyze_video.remote(
                    video_url=request.video_url,
                    prompt=request.prompt,
                    fps=request.fps,
                    max_pixels=request.max_pixels,
                    temperature=request.temperature,
                    top_p=request.top_p,
                    temporal_mode=request.temporal_mode,
                    thinking=request.thinking,
                )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    return web_app

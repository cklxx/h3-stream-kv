"""Chunked causal streaming & native runner for MiniMax-H3 (33B MMDiT).

Supports:
  1. Native offline full-sequence MiniMax-H3 generation (baseline).
  2. Chunked causal streaming generation with:
     - Continuous global 3D-RoPE temporal coordinates matching native MiniMax-H3.
     - Native first-frame boundary keyframe conditioning between consecutive chunks.
     - Clean (t = 1.0) single-pass KV prefill into the 50-layer History KV Cache.
     - Plug-and-play eviction policies from ``h3_stream_kv.eviction``.
  3. Block-level transformer offloading (for safe co-residency on shared GPUs) alongside
     exact KV Cache byte accounting and resident-equivalent VRAM calculation.
"""
from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Collection

import numpy as np
import torch
from PIL import Image

from .cache import H3HistoryKVCache
from .eviction import EvictionConfig
from .processor import StreamKVState, install_stream_kv_processors, restore_processors


def is_scene_cut_chunk(
    chunk_idx: int,
    cut_chunks: Collection[int] | None = None,
    reset_cond_on_prompt_change: bool = False,
    prev_prompt: tuple[torch.Tensor, torch.Tensor] | None = None,
    curr_prompt: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> bool:
    """Return True when ``chunk_idx`` begins a new scene that should not inherit
    first-frame boundary conditioning (``cond_latent`` / ``prefix_clean_latents``)
    from the previous chunk."""
    if chunk_idx <= 0:
        return False
    if cut_chunks is not None and chunk_idx in cut_chunks:
        return True
    if reset_cond_on_prompt_change and prev_prompt is not None and curr_prompt is not None:
        prev_pe, prev_tags = prev_prompt
        curr_pe, curr_tags = curr_prompt
        if prev_pe is curr_pe and prev_tags is curr_tags:
            return False
        if prev_pe.shape != curr_pe.shape or prev_tags.shape != curr_tags.shape:
            return True
        return not (torch.equal(prev_pe, curr_pe) and torch.equal(prev_tags, curr_tags))
    return False


def _prepare_local_index_dir(model_root: Path, tmp_dir: Path) -> Path:
    """Rewrite modular_model_index.json so MiniMaxH3ModularPipeline loads offline."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for item in model_root.iterdir():
        dst = tmp_dir / item.name
        if not dst.exists() and not dst.is_symlink():
            dst.symlink_to(item)
    raw_cfg = json.loads((model_root / "modular_model_index.json").read_text())
    patched = {}
    for k, v in raw_cfg.items():
        if isinstance(v, list) and len(v) >= 3 and isinstance(v[2], dict) and "pretrained_model_name_or_path" in v[2]:
            nv = list(v)
            nd = dict(v[2])
            nd["pretrained_model_name_or_path"] = str(model_root)
            nv[2] = nd
            patched[k] = nv
        else:
            patched[k] = v
    idx_path = tmp_dir / "modular_model_index.json"
    idx_path.unlink(missing_ok=True)
    idx_path.write_text(json.dumps(patched, indent=2))
    return tmp_dir


@dataclass
class RunMetrics:
    """Telemetry returned by a native or streaming MiniMax-H3 generation run."""

    algo: str
    width: int
    height: int
    num_chunks: int
    chunk_pixel_frames: int
    total_pixel_frames: int
    total_latent_frames: int
    budget_frames: int
    num_inference_steps: int
    total_denoise_s: float
    total_prefill_s: float
    total_decode_s: float
    peak_vram_allocated_gib: float
    peak_vram_reserved_gib: float
    transformer_weights_gib: float
    peak_kv_cache_gib: float
    final_kv_cache_gib: float
    resident_equiv_peak_gib: float
    per_chunk_stats: list[dict[str, Any]] = field(default_factory=list)
    sink_diagnostics: dict[str, Any] = field(default_factory=dict)


class H3StreamingRunner:
    """Drives real MiniMax-H3 33B in native or chunked causal streaming KV mode."""

    def __init__(
        self,
        model_root: str | Path = "MiniMaxAI/MiniMax-H3",
        device: str = "cuda:0",
        offload_transformer: bool = True,
        num_blocks_per_group: int = 1,
        tmp_index_dir: str | Path = "/tmp/h3_stream_kv_idx",
    ) -> None:
        from diffusers import MiniMaxH3ModularPipeline
        from diffusers.hooks import apply_group_offloading

        self.model_root = Path(model_root)
        self.device = torch.device(device)
        self.offload_transformer = offload_transformer

        idx_dir = _prepare_local_index_dir(self.model_root, Path(tmp_index_dir))
        self.pipe = MiniMaxH3ModularPipeline.from_pretrained(
            str(idx_dir), local_files_only=True
        )
        self.pipe.load_components(
            workflow="t2va",
            dtype=torch.bfloat16,
            pretrained_model_name_or_path=str(self.model_root),
            local_files_only=True,
        )

        # Measure exact transformer parameter bytes before offloading
        t_bytes = sum(p.numel() * p.element_size() for p in self.pipe.transformer.parameters())
        self.transformer_weights_gib = t_bytes / (1024 ** 3)

        # Text encoder and VAEs are offloaded/onloaded on demand so GPU stays clean
        apply_group_offloading(
            self.pipe.text_encoder,
            onload_device=self.device,
            offload_type="leaf_level",
            use_stream=True,
        )
        if offload_transformer:
            apply_group_offloading(
                self.pipe.transformer,
                onload_device=self.device,
                offload_type="block_level",
                num_blocks_per_group=num_blocks_per_group,
                use_stream=True,
            )
        else:
            self.pipe.transformer.to(self.device)

    @torch.no_grad()
    def encode_prompt(
        self, prompt: str, cache_path: str | Path | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode prompt once with Qwen3-VL text encoder (with optional disk cache)."""
        if cache_path is not None:
            cp = Path(cache_path)
            if cp.exists():
                obj = torch.load(cp, map_location="cpu", weights_only=True)
                if obj.get("prompt") == prompt:
                    return obj["prompt_embeds"], obj["text_token_tags"]

        from diffusers.modular_pipelines.minimax_h3.encoders import get_qwen3vl_prompt_embeds

        token_ids = self.pipe.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        prompt_embeds = get_qwen3vl_prompt_embeds(
            self.pipe.text_encoder,
            self.pipe.processor,
            token_ids,
            {},
            text_encoder_layer=self.pipe.text_encoder_layer,
            device=self.device,
            dtype=torch.bfloat16,
        )
        text_token_tags = torch.full(
            (len(token_ids),), self.pipe.text_tag, dtype=torch.long
        )
        out = (prompt_embeds.detach().cpu(), text_token_tags.detach().cpu())
        if cache_path is not None:
            cp = Path(cache_path)
            cp.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"prompt": prompt, "prompt_embeds": out[0], "text_token_tags": out[1]}, cp)
        torch.cuda.empty_cache()
        return out

    @torch.no_grad()
    def encode_image_latent(self, image: Image.Image, width: int, height: int) -> torch.Tensor:
        """Encode a single RGB PIL image into normalized MiniMax-H3 latent ``(1, 24, 1, H_lat, W_lat)``."""
        img = image.convert("RGB").resize((width, height), Image.BICUBIC)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        pixel_mean = torch.tensor(self.pipe.pixel_mean, device=self.device).view(1, 3, 1, 1, 1)
        pixel_std = torch.tensor(self.pipe.pixel_std, device=self.device).view(1, 3, 1, 1, 1)
        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to(self.device)
        x = (x - pixel_mean) / pixel_std

        self.pipe.vae.to(self.device)
        enc_dtype = next(self.pipe.vae.encoder.parameters()).dtype
        posterior = self.pipe.vae.encode(x.to(enc_dtype), return_dict=False)[0]
        lat = posterior.mode()
        latents_mean = torch.tensor(self.pipe.vae.config.latents_mean, device=self.device).view(1, -1, 1, 1, 1)
        latents_std = torch.tensor(self.pipe.vae.config.latents_std, device=self.device).view(1, -1, 1, 1, 1)
        lat = ((lat.float() - latents_mean) / latents_std).to(torch.bfloat16)
        self.pipe.vae.to("cpu")
        torch.cuda.empty_cache()
        return lat.cpu()

    @torch.no_grad()
    def decode_video_latents(self, latents: torch.Tensor) -> list[Image.Image]:
        """Decode normalized video latents ``(1, 24, F_lat, H_lat, W_lat)`` to PIL frames."""
        self.pipe.vae.to(self.device)
        latents_mean = torch.tensor(self.pipe.vae.config.latents_mean, device=self.device).view(1, -1, 1, 1, 1)
        latents_std = torch.tensor(self.pipe.vae.config.latents_std, device=self.device).view(1, -1, 1, 1, 1)
        pixel_mean = torch.tensor(self.pipe.pixel_mean, device=self.device).view(1, 3, 1, 1, 1)
        pixel_std = torch.tensor(self.pipe.pixel_std, device=self.device).view(1, 3, 1, 1, 1)

        lat = latents.to(self.device, dtype=torch.float32) * latents_std + latents_mean
        dec_dtype = next(self.pipe.vae.decoder.parameters()).dtype
        video = self.pipe.vae.decode(lat.to(dec_dtype), return_dict=False)[0]
        video = (video.float() * pixel_std + pixel_mean).clamp(0.0, 1.0)
        video = video[0].permute(1, 2, 3, 0).cpu().numpy()  # (T, H, W, 3)
        frames = [Image.fromarray((f * 255.0).round().astype(np.uint8)) for f in video]

        self.pipe.vae.to("cpu")
        torch.cuda.empty_cache()
        return frames

    def _build_chunk_layout(
        self,
        text_token_tags: torch.Tensor,
        num_latent_frames: int,
        latent_height: int,
        latent_width: int,
        num_audio_latents: int,
        global_frame_offset: int,
        has_first_cond: bool,
        rope_time_origin: float | None = None,
    ) -> dict[str, Any]:
        """Build `[text | (optional first keyframe) | audio | target video]` packed layout
        with exact continuous global 3D-RoPE temporal coordinates."""
        from diffusers.modular_pipelines.minimax_h3.before_denoise import (
            _frame_position_grid,
            _temporal_position_grid,
        )

        patch_size = tuple(self.pipe.transformer.config.patch_size)
        _, patch_h, patch_w = patch_size
        rows_per_frame = (latent_height // patch_h) * (latent_width // patch_w)
        num_text_tokens = int(text_token_tags.shape[0])
        num_cond_rows = rows_per_frame if has_first_cond else 0
        audio_channels = int(self.pipe.audio_channels)
        num_audio_rows = num_audio_latents * audio_channels
        num_video_rows = num_latent_frames * rows_per_frame
        seq_len = num_text_tokens + num_cond_rows + num_audio_rows + num_video_rows

        cond_start = num_text_tokens
        audio_start = cond_start + num_cond_rows
        video_start = audio_start + num_audio_rows

        # Compute full global temporal grid up to global_frame_offset + num_latent_frames
        # Use a fixed clock origin across chunks when progressive per-chunk prompts vary in length.
        t_origin = float(num_text_tokens) if rope_time_origin is None else float(rope_time_origin)
        total_f = global_frame_offset + num_latent_frames
        full_t_grid = _temporal_position_grid(total_f, t_origin)
        chunk_t_grid = full_t_grid[global_frame_offset:total_f]

        frame_grid, width_grid = _frame_position_grid(latent_height, latent_width, patch_h, patch_w)

        position_ids = torch.zeros(seq_len, 3, dtype=torch.float64)
        position_ids[:num_text_tokens, 0] = torch.arange(num_text_tokens, dtype=torch.float64)

        if has_first_cond:
            position_ids[cond_start:audio_start, 0] = float(chunk_t_grid[0])
            position_ids[cond_start:audio_start, 1:] = frame_grid

        # Audio time aligns with chunk's global start time
        audio_origin = float(chunk_t_grid[0])
        audio_time = audio_origin + torch.arange(num_audio_latents, dtype=torch.float64)
        position_ids[audio_start:video_start, 0] = audio_time.repeat(audio_channels)
        position_ids[audio_start:video_start, 2] = torch.cat(
            [
                torch.full((num_audio_latents,), float(width_grid[0]), dtype=torch.float64),
                torch.full((num_audio_rows - num_audio_latents,), float(width_grid[-1]), dtype=torch.float64),
            ]
        )

        video_pos = torch.empty(num_latent_frames, rows_per_frame, 3, dtype=torch.float64)
        video_pos[:, :, 0] = chunk_t_grid[:, None]
        video_pos[:, :, 1:] = frame_grid[None]
        position_ids[video_start:] = video_pos.reshape(-1, 3)

        video_indices = torch.cat(
            [torch.arange(cond_start, audio_start), torch.arange(video_start, seq_len)]
        )
        audio_indices = torch.arange(audio_start, video_start)
        text_indices = torch.arange(num_text_tokens)

        token_tags = torch.empty(seq_len, dtype=torch.long)
        token_tags[text_indices] = text_token_tags.to(torch.long)
        token_tags[audio_indices] = int(self.pipe.audio_tag)
        token_tags[video_indices] = int(self.pipe.video_tag)

        return {
            "position_ids": position_ids.to(self.device, dtype=torch.float32),
            "token_tags": token_tags.to(self.device),
            "video_indices": video_indices.to(self.device),
            "audio_indices": audio_indices.to(self.device),
            "text_indices": text_indices.to(self.device),
            "num_condition_video_rows": num_cond_rows,
            "video_slice": slice(video_start, seq_len),
            "rows_per_frame": rows_per_frame,
        }

    def _denoise_single_chunk(
        self,
        prompt_embeds: torch.Tensor,
        text_token_tags: torch.Tensor,
        num_latent_frames: int,
        latent_height: int,
        latent_width: int,
        num_audio_latents: int,
        global_frame_offset: int,
        cond_latent: torch.Tensor | None,
        num_inference_steps: int,
        seed: int,
        stream_state: StreamKVState | None = None,
        score_step_stride: int = 2,
        record_sink_step: int | None = None,
        prefix_clean_latents: torch.Tensor | None = None,
        rope_time_origin: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Denoise one chunk (native or attending to StreamKVState.cache).

        When ``prefix_clean_latents`` of shape ``(1, C, K, H_lat, W_lat)`` is supplied,
        the leading ``K`` target latent frames are clamped to clean ``t = 1.0``
        (Diffusion-Forcing / RePaint prefix conditioning) to preserve exact motion
        velocity and direction across chunk seams.
        """
        from diffusers.modular_pipelines.minimax_h3.before_denoise import (
            MiniMaxH3SetTimestepsStep,
            patchify_video_latents,
        )
        from diffusers.schedulers import MiniMaxH3Scheduler

        patch_size = tuple(self.pipe.transformer.config.patch_size)
        in_ch = int(self.pipe.transformer.config.in_channels)
        audio_in_ch = int(self.pipe.transformer.config.audio_in_channels)
        audio_channels = int(self.pipe.audio_channels)
        _, patch_h, patch_w = patch_size
        rows_per_frame = (latent_height // patch_h) * (latent_width // patch_w)
        patch_dim = in_ch * patch_h * patch_w

        layout = self._build_chunk_layout(
            text_token_tags=text_token_tags,
            num_latent_frames=num_latent_frames,
            latent_height=latent_height,
            latent_width=latent_width,
            num_audio_latents=num_audio_latents,
            global_frame_offset=global_frame_offset,
            has_first_cond=cond_latent is not None,
            rope_time_origin=rope_time_origin,
        )

        # Fresh schedulers per chunk
        vid_sched = MiniMaxH3Scheduler.from_config(self.pipe.scheduler.config)
        aud_sched = MiniMaxH3Scheduler.from_config(self.pipe.audio_scheduler.config)
        vid_sched.set_timesteps(num_inference_steps, device=self.device)
        aud_sched.set_timesteps(num_inference_steps, device=self.device)

        gen = torch.Generator(device=self.device).manual_seed(seed)
        target_video = torch.randn(
            (num_latent_frames * rows_per_frame, patch_dim),
            generator=gen,
            device=self.device,
            dtype=torch.bfloat16,
        )

        prefix_rows_count = 0
        if prefix_clean_latents is not None:
            k_pref = int(prefix_clean_latents.shape[2])
            if k_pref > 0:
                pref_rows = patchify_video_latents(
                    prefix_clean_latents.to(self.device, dtype=torch.bfloat16), patch_size
                )
                prefix_rows_count = int(pref_rows.shape[0])
                target_video[:prefix_rows_count] = pref_rows

        if cond_latent is not None:
            cond_rows = patchify_video_latents(
                cond_latent.to(self.device, dtype=torch.bfloat16), patch_size
            )
            video_latents = torch.cat([cond_rows, target_video], dim=0)
        else:
            video_latents = target_video

        audio_latents = torch.randn(
            (num_audio_latents * audio_channels, audio_in_ch),
            generator=gen,
            device=self.device,
            dtype=torch.bfloat16,
        )
        prompt_dev = prompt_embeds.to(self.device, dtype=torch.bfloat16)

        num_cond_rows = layout["num_condition_video_rows"]
        num_clamped_rows = num_cond_rows + prefix_rows_count
        num_text = int(text_token_tags.shape[0])

        # Build per-step timestep plans (clamped prefix rows stay clean at t=1.0)
        cond_ts_val = 1.0 if prefix_rows_count > 0 else float(self.pipe.keyframe_noise_aug)
        row_plans = [
            tuple(
                t.to(self.device)
                for t in MiniMaxH3SetTimestepsStep.build_row_timesteps(
                    layout["video_indices"],
                    layout["audio_indices"],
                    num_clamped_rows,
                    0,
                    num_text,
                    float(vt),
                    float(at),
                    max(float(vt), cond_ts_val),
                    1.0,
                )
            )
            for vt, at in zip(vid_sched.timesteps, aud_sched.timesteps)
        ]

        t0 = time.monotonic()
        for step_i, vt in enumerate(vid_sched.timesteps):
            unique_ts, ts_idx = row_plans[step_i]
            if stream_state is not None:
                stream_state.curr_video_slice = layout["video_slice"]
                stream_state.collect_scores = (
                    stream_state.mode == "denoise_cached"
                    and (step_i % max(1, score_step_stride) == 0)
                )
                stream_state.record_native_sink_diag = (
                    record_sink_step is not None and step_i == record_sink_step
                )

            out = self.pipe.transformer(
                hidden_states=video_latents.unsqueeze(0),
                audio_hidden_states=audio_latents.unsqueeze(0),
                encoder_hidden_states=prompt_dev,
                timestep=unique_ts,
                timestep_indices=ts_idx,
                token_tags=layout["token_tags"],
                position_ids=layout["position_ids"],
                video_indices=layout["video_indices"],
                audio_indices=layout["audio_indices"],
                text_indices=layout["text_indices"],
                return_dict=True,
            )

            video_latents[num_clamped_rows:] = vid_sched.step(
                out.sample[0, num_clamped_rows:].float(),
                vt,
                video_latents[num_clamped_rows:],
                return_dict=False,
            )[0]
            audio_latents = aud_sched.step(
                out.audio_sample[0].float(),
                aud_sched.timesteps[step_i],
                audio_latents,
                return_dict=False,
            )[0]

        denoise_s = time.monotonic() - t0
        clean_video_rows = video_latents[num_cond_rows:].detach()
        clean_audio_rows = audio_latents.detach()

        # Unpatchify target video rows -> (1, C, F_lat, H_lat, W_lat)
        grid_h = latent_height // patch_h
        grid_w = latent_width // patch_w
        vid_5d = (
            clean_video_rows.view(1, num_latent_frames, grid_h, grid_w, in_ch, 1, patch_h, patch_w)
            .permute(0, 4, 1, 5, 2, 6, 3, 7)
            .reshape(1, in_ch, num_latent_frames, latent_height, latent_width)
            .contiguous()
        )
        return vid_5d, clean_audio_rows, {"denoise_s": denoise_s, "layout": layout}

    @torch.no_grad()
    def _prefill_clean_chunk(
        self,
        prompt_embeds: torch.Tensor,
        text_token_tags: torch.Tensor,
        clean_video_5d: torch.Tensor,
        clean_audio_rows: torch.Tensor,
        global_frame_offset: int,
        stream_state: StreamKVState,
        skip_leading_frames: int = 0,
        rope_time_origin: float | None = None,
    ) -> float:
        """Run a single clean (t = 1.0) forward pass to populate 50-layer History KV Cache.

        If ``skip_leading_frames > 0``, the full chunk runs in the forward pass for clean
        context, but only frames ``skip_leading_frames:`` are appended to the cache so
        overlapping boundary frames are never duplicated.
        """
        from diffusers.modular_pipelines.minimax_h3.before_denoise import (
            MiniMaxH3SetTimestepsStep,
            patchify_video_latents,
        )

        _, _, num_latent_frames, latent_height, latent_width = clean_video_5d.shape
        patch_size = tuple(self.pipe.transformer.config.patch_size)
        audio_channels = int(self.pipe.audio_channels)
        num_audio_latents = int(clean_audio_rows.shape[0]) // audio_channels

        layout = self._build_chunk_layout(
            text_token_tags=text_token_tags,
            num_latent_frames=num_latent_frames,
            latent_height=latent_height,
            latent_width=latent_width,
            num_audio_latents=num_audio_latents,
            global_frame_offset=global_frame_offset,
            has_first_cond=False,
            rope_time_origin=rope_time_origin,
        )

        video_rows = patchify_video_latents(clean_video_5d.to(self.device, dtype=torch.bfloat16), patch_size)
        unique_ts, ts_idx = (
            t.to(self.device)
            for t in MiniMaxH3SetTimestepsStep.build_row_timesteps(
                layout["video_indices"],
                layout["audio_indices"],
                0,
                0,
                int(text_token_tags.shape[0]),
                1.0,  # clean t = 1.0
                1.0,
                1.0,
                1.0,
            )
        )

        rpf = layout["rows_per_frame"]
        v_start = layout["video_slice"].start + skip_leading_frames * rpf
        v_stop = layout["video_slice"].stop
        stream_state.mode = "prefill_clean"
        stream_state.collect_scores = False
        stream_state.record_native_sink_diag = False
        stream_state.curr_video_slice = slice(v_start, v_stop)
        stream_state.curr_frame_ids = list(
            range(global_frame_offset + skip_leading_frames, global_frame_offset + num_latent_frames)
        )

        t0 = time.monotonic()
        self.pipe.transformer(
            hidden_states=video_rows.unsqueeze(0),
            audio_hidden_states=clean_audio_rows.to(self.device, dtype=torch.bfloat16).unsqueeze(0),
            encoder_hidden_states=prompt_embeds.to(self.device, dtype=torch.bfloat16),
            timestep=unique_ts,
            timestep_indices=ts_idx,
            token_tags=layout["token_tags"],
            position_ids=layout["position_ids"],
            video_indices=layout["video_indices"],
            audio_indices=layout["audio_indices"],
            text_indices=layout["text_indices"],
            return_dict=True,
        )
        return time.monotonic() - t0

    @torch.no_grad()
    def run_native(
        self,
        prompt_embeds: torch.Tensor,
        text_token_tags: torch.Tensor,
        width: int,
        height: int,
        num_pixel_frames: int,
        num_inference_steps: int = 16,
        seed: int = 42,
        anchor_image: Image.Image | None = None,
        record_sink_diag: bool = False,
        decode: bool = True,
    ) -> tuple[list[Image.Image], torch.Tensor, RunMetrics]:
        """Run native offline full-sequence MiniMax-H3 generation."""
        from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
            align_num_frames,
            audio_latent_num_frames,
            video_latent_num_frames,
        )

        aligned_px = align_num_frames(num_pixel_frames, self.pipe.vae_frames_per_chunk, self.pipe.vae_latents_per_chunk)
        num_lat_f = video_latent_num_frames(aligned_px, self.pipe.vae_frames_per_chunk, self.pipe.vae_latents_per_chunk)
        num_aud_f = audio_latent_num_frames(aligned_px, self.pipe.fps)
        lat_h, lat_w = height // self.pipe.vae_spatial_compression_ratio, width // self.pipe.vae_spatial_compression_ratio
        _, ph, pw = self.pipe.transformer.config.patch_size

        cond_lat = self.encode_image_latent(anchor_image, width, height) if anchor_image is not None else None

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)

        state = None
        originals = None
        if record_sink_diag:
            dummy_cache = H3HistoryKVCache(
                num_layers=int(self.pipe.transformer.config.num_layers),
                num_heads=int(self.pipe.transformer.config.num_attention_heads),
                head_dim=int(self.pipe.transformer.config.attention_head_dim),
                grid_h=lat_h // ph,
                grid_w=lat_w // pw,
                store_device=str(self.device),
            )
            state = StreamKVState(cache=dummy_cache, mode="passthrough")
            originals = install_stream_kv_processors(self.pipe.transformer, state)

        try:
            vid_5d, _, info = self._denoise_single_chunk(
                prompt_embeds=prompt_embeds,
                text_token_tags=text_token_tags,
                num_latent_frames=num_lat_f,
                latent_height=lat_h,
                latent_width=lat_w,
                num_audio_latents=num_aud_f,
                global_frame_offset=0,
                cond_latent=cond_lat,
                num_inference_steps=num_inference_steps,
                seed=seed,
                stream_state=state,
                record_sink_step=num_inference_steps // 2 if record_sink_diag else None,
            )
        finally:
            if originals is not None:
                restore_processors(self.pipe.transformer, originals)

        peak_alloc = torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
        peak_res = torch.cuda.max_memory_reserved(self.device) / (1024 ** 3)
        res_equiv = peak_alloc + (self.transformer_weights_gib if self.offload_transformer else 0.0)

        t_dec = time.monotonic()
        frames = self.decode_video_latents(vid_5d) if decode else []
        dec_s = time.monotonic() - t_dec

        metrics = RunMetrics(
            algo="native_full_seq",
            width=width,
            height=height,
            num_chunks=1,
            chunk_pixel_frames=aligned_px,
            total_pixel_frames=aligned_px,
            total_latent_frames=num_lat_f,
            budget_frames=num_lat_f,
            num_inference_steps=num_inference_steps,
            total_denoise_s=info["denoise_s"],
            total_prefill_s=0.0,
            total_decode_s=dec_s,
            peak_vram_allocated_gib=peak_alloc,
            peak_vram_reserved_gib=peak_res,
            transformer_weights_gib=self.transformer_weights_gib,
            peak_kv_cache_gib=0.0,
            final_kv_cache_gib=0.0,
            resident_equiv_peak_gib=res_equiv,
            sink_diagnostics=state.diag_records if state is not None else {},
        )
        return frames, vid_5d.cpu(), metrics

    @torch.no_grad()
    def run_streaming(
        self,
        prompt_embeds: torch.Tensor,
        text_token_tags: torch.Tensor,
        width: int,
        height: int,
        num_chunks: int,
        chunk_pixel_frames: int,
        eviction_config: EvictionConfig,
        num_inference_steps: int = 16,
        seed: int = 42,
        anchor_image: Image.Image | None = None,
        use_history_kv: bool = True,
        hist_attn_bias: float = 0.0,
        score_step_stride: int = 2,
        decode: bool = True,
        overlap_lat: int = 0,
        chunk_prompts: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        cut_chunks: Collection[int] | None = None,
        reset_cond_on_prompt_change: bool = False,
    ) -> tuple[list[Image.Image], torch.Tensor, RunMetrics]:
        """Run chunked causal streaming generation with 50-layer History KV Cache.

        Args:
            overlap_lat: Number of clean latent frames carried over from the end of
                Chunk ``c-1`` into the start of Chunk ``c`` at ``t = 1.0`` (Diffusion-Forcing
                prefix clamping). Use ``2`` (exact ``(1, 4)`` VAE phase match = 5 pixel frames)
                for smooth motion velocity & direction continuity across chunk seams.
            chunk_prompts: Optional list of ``(prompt_embeds, text_token_tags)`` per chunk
                for progressive multi-chunk storyboards instead of repeating one action prompt.
            cut_chunks: Optional collection of 0-based chunk indices that start after a hard
                scene cut. At these boundaries, previous-chunk pixel anchors (``cond_latent``
                and ``prefix_clean_latents``) are omitted while History KV Cache remains active.
            reset_cond_on_prompt_change: If True, automatically treat any chunk whose
                ``chunk_prompts`` entry differs from the preceding chunk as a scene cut.
        """
        from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
            align_num_frames,
            audio_latent_num_frames,
            video_latent_num_frames,
        )

        aligned_c0 = align_num_frames(chunk_pixel_frames, self.pipe.vae_frames_per_chunk, self.pipe.vae_latents_per_chunk)
        lat_c0 = video_latent_num_frames(aligned_c0, self.pipe.vae_frames_per_chunk, self.pipe.vae_latents_per_chunk)
        aud_c0 = audio_latent_num_frames(aligned_c0, self.pipe.fps)

        lat_h = height // self.pipe.vae_spatial_compression_ratio
        lat_w = width // self.pipe.vae_spatial_compression_ratio
        _, ph, pw = self.pipe.transformer.config.patch_size
        grid_h, grid_w = lat_h // ph, lat_w // pw

        cond_lat_0 = self.encode_image_latent(anchor_image, width, height) if anchor_image is not None else None

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)

        cache = H3HistoryKVCache(
            num_layers=int(self.pipe.transformer.config.num_layers),
            num_heads=int(self.pipe.transformer.config.num_attention_heads),
            head_dim=int(self.pipe.transformer.config.attention_head_dim),
            grid_h=grid_h,
            grid_w=grid_w,
            config=eviction_config,
            store_device=str(self.device),
            dtype=torch.bfloat16,
        )
        state = StreamKVState(cache=cache, mode="passthrough", hist_attn_bias=hist_attn_bias)
        originals = install_stream_kv_processors(self.pipe.transformer, state)

        all_latents: list[torch.Tensor] = []
        per_chunk_stats: list[dict[str, Any]] = []
        total_denoise_s = 0.0
        total_prefill_s = 0.0
        total_decode_s = 0.0
        peak_kv_gib = 0.0
        global_frame_offset = 0

        # Fixed RoPE time origin across all chunks (safe even when per-chunk prompt lengths differ)
        rope_origin = float(
            max(int(t.shape[0]) for _, t in chunk_prompts)
            if chunk_prompts
            else int(text_token_tags.shape[0])
        )

        try:
            prev_last_lat = cond_lat_0
            prev_overlap_lat: torch.Tensor | None = None
            prev_prompt_pair: tuple[torch.Tensor, torch.Tensor] | None = None
            cut_chunk_set = set(cut_chunks) if cut_chunks is not None else None
            for c_idx in range(num_chunks):
                if c_idx == 0 or not use_history_kv:
                    state.mode = "passthrough"
                else:
                    state.mode = "denoise_cached"

                pe_c, tags_c = (
                    chunk_prompts[min(c_idx, len(chunk_prompts) - 1)]
                    if chunk_prompts
                    else (prompt_embeds, text_token_tags)
                )
                curr_prompt_pair = (pe_c, tags_c)
                is_cut = is_scene_cut_chunk(
                    chunk_idx=c_idx,
                    cut_chunks=cut_chunk_set,
                    reset_cond_on_prompt_change=reset_cond_on_prompt_change,
                    prev_prompt=prev_prompt_pair,
                    curr_prompt=curr_prompt_pair,
                )

                # When overlap_lat > 0 on c_idx > 0 (and not a hard scene cut), prefix_clean_latents
                # clamps the first overlap_lat frames directly at t=1.0 (preserving motion velocity
                # & direction), so no separate duplicate "first" keyframe anchor is needed.
                use_prefix = (
                    c_idx > 0
                    and not is_cut
                    and overlap_lat > 0
                    and prev_overlap_lat is not None
                )
                chunk_cond_lat = None if (use_prefix or is_cut) else prev_last_lat
                chunk_offset = global_frame_offset - (overlap_lat if use_prefix else 0)

                vid_5d, aud_rows, info = self._denoise_single_chunk(
                    prompt_embeds=pe_c,
                    text_token_tags=tags_c,
                    num_latent_frames=lat_c0,
                    latent_height=lat_h,
                    latent_width=lat_w,
                    num_audio_latents=aud_c0,
                    global_frame_offset=chunk_offset,
                    cond_latent=chunk_cond_lat,
                    num_inference_steps=num_inference_steps,
                    seed=seed + c_idx * 1009,
                    stream_state=state,
                    score_step_stride=score_step_stride,
                    prefix_clean_latents=(prev_overlap_lat if use_prefix else None),
                    rope_time_origin=rope_origin,
                )
                total_denoise_s += info["denoise_s"]

                skip_lead = overlap_lat if use_prefix else 0
                all_latents.append(vid_5d[:, :, skip_lead:, :, :].cpu())

                # Prepare boundary handoff for next chunk
                prev_last_lat = vid_5d[:, :, -1:, :, :].detach().cpu()
                prev_prompt_pair = curr_prompt_pair
                if overlap_lat > 0:
                    prev_overlap_lat = vid_5d[:, :, -overlap_lat:, :, :].detach().cpu()

                # Exact PR #1 Later-Use 2-tier lifecycle: [Store (B_store) | Recent Chunk (L_c)]
                prefill_s = 0.0
                evict_ms = 0.0
                jacc = 1.0
                kept_fids = None
                pre_evict_kv_gib = cache.total_gib() if use_history_kv else 0.0
                if use_history_kv:
                    if c_idx > 0:
                        cache.collect_sink_stats()
                        t_ev = time.monotonic()
                        dec = cache.evict_if_needed()
                        evict_ms = (time.monotonic() - t_ev) * 1000.0
                        if dec is not None:
                            jacc = dec.cross_layer_jaccard
                            kept_fids = dec.kept_frame_ids
                        cache.decay_scores(0.85)

                    prefill_s = self._prefill_clean_chunk(
                        prompt_embeds=pe_c,
                        text_token_tags=tags_c,
                        clean_video_5d=vid_5d,
                        clean_audio_rows=aud_rows,
                        global_frame_offset=chunk_offset,
                        stream_state=state,
                        skip_leading_frames=skip_lead,
                        rope_time_origin=rope_origin,
                    )
                    total_prefill_s += prefill_s
                    post_evict_kv_gib = cache.total_gib()
                    peak_kv_gib = max(peak_kv_gib, pre_evict_kv_gib, post_evict_kv_gib)
                else:
                    post_evict_kv_gib = 0.0

                global_frame_offset += (lat_c0 - skip_lead)

                chunk_peak_alloc = torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
                per_chunk_stats.append(
                    {
                        "chunk": c_idx,
                        "total_latent_frames_so_far": global_frame_offset,
                        "denoise_s": round(info["denoise_s"], 3),
                        "prefill_s": round(prefill_s, 3),
                        "evict_ms": round(evict_ms, 2),
                        "kv_tokens_post_evict": cache.seq_len,
                        "kv_gib_pre_evict": round(pre_evict_kv_gib, 3),
                        "kv_gib_post_evict": round(post_evict_kv_gib, 3),
                        "peak_alloc_gib": round(chunk_peak_alloc, 3),
                        "cross_layer_jaccard": round(jacc, 4),
                        "kept_frame_ids": kept_fids,
                    }
                )
        finally:
            restore_processors(self.pipe.transformer, originals)

        peak_alloc = torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
        peak_res = torch.cuda.max_memory_reserved(self.device) / (1024 ** 3)
        final_kv_gib = cache.total_gib()
        res_equiv = peak_alloc + (self.transformer_weights_gib if self.offload_transformer else 0.0)
        cat_latents = torch.cat(all_latents, dim=2)

        # Decode concatenated unique latents in one continuous pass when overlap_lat > 0
        # (preserves exact (1, 4, 4, 4, 4) VAE temporal continuity with zero chunk seams!)
        all_frames: list[Image.Image] = []
        if decode:
            td = time.monotonic()
            if overlap_lat > 0:
                all_frames = self.decode_video_latents(cat_latents)
            else:
                for c_idx, c_lat in enumerate(all_latents):
                    c_imgs = self.decode_video_latents(c_lat)
                    all_frames.extend(c_imgs if c_idx == 0 else c_imgs[1:])
            total_decode_s = time.monotonic() - td

        metrics = RunMetrics(
            algo=eviction_config.algo if use_history_kv else "i2v_no_kv",
            width=width,
            height=height,
            num_chunks=num_chunks,
            chunk_pixel_frames=aligned_c0,
            total_pixel_frames=len(all_frames) if decode else aligned_c0 * num_chunks,
            total_latent_frames=global_frame_offset,
            budget_frames=eviction_config.budget_frames if use_history_kv else 0,
            num_inference_steps=num_inference_steps,
            total_denoise_s=total_denoise_s,
            total_prefill_s=total_prefill_s,
            total_decode_s=total_decode_s,
            peak_vram_allocated_gib=peak_alloc,
            peak_vram_reserved_gib=peak_res,
            transformer_weights_gib=self.transformer_weights_gib,
            peak_kv_cache_gib=peak_kv_gib,
            final_kv_cache_gib=final_kv_gib,
            resident_equiv_peak_gib=res_equiv,
            per_chunk_stats=per_chunk_stats,
            sink_diagnostics={"history_steps": cache.sink_diagnostics},
        )
        return all_frames, cat_latents, metrics

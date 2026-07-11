import gc
import os
import re
import shutil
import subprocess

import torch
import torch.nn.functional as F
from PIL import Image

import comfy.model_management as model_management
import comfy.utils
import folder_paths


class TutuStreamUpscaleVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "upscale_model": ("UPSCALE_MODEL",),
                "target_width": (
                    "INT",
                    {"default": 8640, "min": 256, "max": 16384, "step": 16},
                ),
                "target_height": (
                    "INT",
                    {"default": 4320, "min": 128, "max": 8192, "step": 16},
                ),
                "frame_rate": (
                    "FLOAT",
                    {"default": 24.0, "min": 1.0, "max": 120.0, "step": 1.0},
                ),
                "tile_size": (
                    "INT",
                    {"default": 512, "min": 128, "max": 1024, "step": 64},
                ),
                "tile_overlap": (
                    "INT",
                    {"default": 32, "min": 0, "max": 128, "step": 8},
                ),
                "seam_padding": (
                    "INT",
                    {"default": 32, "min": 0, "max": 128, "step": 8},
                ),
                "filename_prefix": (
                    "STRING",
                    {"default": "TUTU_8K_360VR_Outpaint"},
                ),
                "encoder": (["h264_nvenc", "libx264"],),
                "crf": ("INT", {"default": 17, "min": 0, "max": 51, "step": 1}),
                "preset": (["veryfast", "faster", "fast", "medium"],),
            },
            "optional": {"audio": ("AUDIO",)},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("video_path",)
    FUNCTION = "upscale_and_save"
    OUTPUT_NODE = True
    CATEGORY = "TUTU/360VR"

    @staticmethod
    def _next_output_path(filename_prefix):
        output_dir = folder_paths.get_output_directory()
        full_folder, filename, _, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, output_dir
        )
        os.makedirs(full_folder, exist_ok=True)
        matcher = re.compile(rf"{re.escape(filename)}_(\d+)\D*\..+", re.IGNORECASE)
        counter = 0
        for existing in os.listdir(full_folder):
            match = matcher.fullmatch(existing)
            if match:
                counter = max(counter, int(match.group(1)))
        counter += 1
        stem = f"{filename}_{counter:05}"
        return full_folder, subfolder, stem

    @staticmethod
    def _ffmpeg_path():
        path = shutil.which("ffmpeg")
        if path:
            return path
        try:
            import imageio_ffmpeg

            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception as exc:
            raise RuntimeError("FFmpeg is required for 8K video output") from exc

    @staticmethod
    def _nvenc_available(ffmpeg):
        try:
            probe = subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=size=64x64:rate=1",
                    "-frames:v",
                    "1",
                    "-c:v",
                    "h264_nvenc",
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                timeout=20,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        return probe.returncode == 0

    @staticmethod
    def _circular_pad_width(frame_chw, padding):
        if padding <= 0:
            return frame_chw
        padding = min(padding, frame_chw.shape[-1] // 4)
        return torch.cat(
            (frame_chw[..., -padding:], frame_chw, frame_chw[..., :padding]), dim=-1
        )

    def _upscale_frame(
        self,
        frame,
        upscale_model,
        device,
        output_device,
        target_width,
        target_height,
        tile_size,
        tile_overlap,
        seam_padding,
        pbar,
    ):
        source = frame.unsqueeze(0).movedim(-1, -3).to(device)
        source = self._circular_pad_width(source, seam_padding)
        scale = float(upscale_model.scale)
        tile = tile_size

        while True:
            try:
                result = comfy.utils.tiled_scale(
                    source,
                    lambda tile_image: upscale_model(tile_image.float()),
                    tile_x=tile,
                    tile_y=tile,
                    overlap=tile_overlap,
                    upscale_amount=upscale_model.scale,
                    pbar=pbar,
                    output_device=output_device,
                )
                break
            except Exception as exc:
                model_management.raise_non_oom(exc)
                tile //= 2
                if tile < 128:
                    raise

        if seam_padding > 0:
            crop = round(min(seam_padding, frame.shape[1] // 4) * scale)
            if crop > 0:
                result = result[..., crop:-crop]

        if result.shape[-1] != target_width or result.shape[-2] != target_height:
            result = F.interpolate(
                result,
                size=(target_height, target_width),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )

        result = result.clamp(0.0, 1.0).movedim(-3, -1)
        output = (result.mul(255.0).add(0.5)).clamp(0, 255).to(torch.uint8)
        output = output.cpu().numpy()[0]
        del source, result
        return output

    def upscale_and_save(
        self,
        images,
        upscale_model,
        target_width,
        target_height,
        frame_rate,
        tile_size,
        tile_overlap,
        seam_padding,
        filename_prefix,
        encoder,
        crf,
        preset,
        audio=None,
    ):
        if not isinstance(images, torch.Tensor) or len(images) == 0:
            raise ValueError("At least one image frame is required")
        if target_width % 2 or target_height % 2:
            raise ValueError("H.264 output dimensions must be even")
        if tile_overlap >= tile_size:
            raise ValueError("Tile overlap must be smaller than tile size")
        waveform = None
        if audio is not None:
            waveform = audio.get("waveform") if isinstance(audio, dict) else None
            sample_rate = audio.get("sample_rate") if isinstance(audio, dict) else None
            if not isinstance(waveform, torch.Tensor) or waveform.ndim != 3:
                raise ValueError("Audio waveform must have shape [batch, channels, samples]")
            if waveform.shape[0] != 1:
                raise ValueError("Audio input must contain exactly one batch item")
            if not isinstance(sample_rate, int) or sample_rate <= 0:
                raise ValueError("Audio sample_rate must be a positive integer")

        full_folder, subfolder, stem = self._next_output_path(filename_prefix)
        silent_path = os.path.join(full_folder, f"{stem}.mp4")
        final_path = silent_path
        preview_path = os.path.join(full_folder, f"{stem}.png")
        ffmpeg = self._ffmpeg_path()
        if encoder == "h264_nvenc" and not self._nvenc_available(ffmpeg):
            print("TUTU 8K stream: NVENC unavailable, falling back to libx264")
            encoder = "libx264"
        command = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s:v",
            f"{target_width}x{target_height}",
            "-r",
            str(frame_rate),
            "-i",
            "-",
            "-an",
        ]
        if encoder == "h264_nvenc":
            nvenc_presets = {
                "veryfast": "p4",
                "faster": "p5",
                "fast": "p6",
                "medium": "p7",
            }
            command += [
                "-c:v",
                "h264_nvenc",
                "-preset",
                nvenc_presets[preset],
                "-tune",
                "hq",
                "-rc",
                "vbr",
                "-cq",
                str(crf),
                "-b:v",
                "0",
            ]
        else:
            command += [
                "-c:v",
                "libx264",
                "-preset",
                preset,
                "-crf",
                str(crf),
            ]
        command += [
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            silent_path,
        ]

        device = model_management.get_torch_device()
        output_device = model_management.intermediate_device()
        padded_width = images.shape[2] + 2 * min(seam_padding, images.shape[2] // 4)
        steps_per_frame = comfy.utils.get_tiled_scale_steps(
            padded_width,
            images.shape[1],
            tile_x=tile_size,
            tile_y=tile_size,
            overlap=tile_overlap,
        )
        pbar = comfy.utils.ProgressBar(len(images) * steps_per_frame)
        process = None
        try:
            upscale_model.to(device)
            process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stderr=subprocess.PIPE
            )
            for index, frame in enumerate(images):
                output = self._upscale_frame(
                    frame,
                    upscale_model,
                    device,
                    output_device,
                    target_width,
                    target_height,
                    tile_size,
                    tile_overlap,
                    seam_padding,
                    pbar,
                )
                if index == 0:
                    Image.fromarray(output).save(preview_path, compress_level=4)
                process.stdin.write(output.tobytes())
                del output
            process.stdin.close()
            stderr = process.stderr.read()
            return_code = process.wait()
            if return_code != 0:
                raise RuntimeError(stderr.decode("utf-8", errors="replace"))
        except Exception as exc:
            error_detail = b""
            if process is not None:
                if process.stdin is not None and not process.stdin.closed:
                    try:
                        process.stdin.close()
                    except OSError:
                        pass
                if process.poll() is None:
                    process.kill()
                if process.stderr is not None:
                    try:
                        error_detail = process.stderr.read()
                    except OSError:
                        pass
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            for partial_path in (silent_path, preview_path):
                if os.path.exists(partial_path):
                    os.remove(partial_path)
            if isinstance(exc, (BrokenPipeError, OSError)) and error_detail:
                raise RuntimeError(
                    error_detail.decode("utf-8", errors="replace")
                ) from exc
            raise
        finally:
            if process is not None:
                for pipe in (process.stdin, process.stderr):
                    if pipe is not None and not pipe.closed:
                        pipe.close()
            upscale_model.to("cpu")
            gc.collect()
            model_management.soft_empty_cache()

        if waveform is not None:
            audio_path = os.path.join(full_folder, f"{stem}-audio.mp4")
            channels = waveform.size(1)
            duration = len(images) / frame_rate
            mux_command = [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                silent_path,
                "-ar",
                str(audio["sample_rate"]),
                "-ac",
                str(channels),
                "-f",
                "f32le",
                "-i",
                "-",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-af",
                f"apad=whole_dur={duration + 1}",
                "-shortest",
                audio_path,
            ]
            audio_data = (
                waveform[0]
                .transpose(0, 1)
                .contiguous()
                .to(device="cpu", dtype=torch.float32)
                .numpy()
                .tobytes()
            )
            result = subprocess.run(mux_command, input=audio_data, capture_output=True)
            if result.returncode != 0:
                if os.path.exists(audio_path):
                    os.remove(audio_path)
                raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))
            os.remove(silent_path)
            final_path = audio_path

        preview = {
            "filename": os.path.basename(final_path),
            "subfolder": subfolder,
            "type": "output",
            "format": "video/h264-mp4",
            "frame_rate": frame_rate,
            "workflow": os.path.basename(preview_path),
            "fullpath": final_path,
        }
        return {"ui": {"gifs": [preview]}, "result": (final_path,)}


NODE_CLASS_MAPPINGS = {"TutuStreamUpscaleVideo": TutuStreamUpscaleVideo}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TutuStreamUpscaleVideo": "TUTU Stream 8K 360 Video Upscale"
}

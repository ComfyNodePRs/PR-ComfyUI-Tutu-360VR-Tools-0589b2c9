import importlib.util
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]


def install_comfy_stubs_if_needed():
    try:
        import comfy.model_management  # noqa: F401
        import comfy.utils  # noqa: F401
        import folder_paths  # noqa: F401

        return
    except ModuleNotFoundError:
        pass

    comfy = types.ModuleType("comfy")
    comfy.__path__ = []
    comfy_utils = types.ModuleType("comfy.utils")
    model_management = types.ModuleType("comfy.model_management")
    folder_paths = types.ModuleType("folder_paths")
    comfy.utils = comfy_utils
    comfy.model_management = model_management
    sys.modules["comfy"] = comfy
    sys.modules["comfy.utils"] = comfy_utils
    sys.modules["comfy.model_management"] = model_management
    sys.modules["folder_paths"] = folder_paths


install_comfy_stubs_if_needed()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STREAM = load_module("tutu_stream_upscale_tests", ROOT / "stream_upscale.py")


class IdentityUpscale(torch.nn.Module):
    scale = 1

    def __init__(self):
        super().__init__()
        self.to_calls = []

    def forward(self, image):
        return image

    def to(self, *args, **kwargs):
        if args:
            self.to_calls.append(str(args[0]))
        return super().to(*args, **kwargs)


class DummyProgressBar:
    def __init__(self, total):
        self.total = total


@pytest.fixture
def stream_environment(monkeypatch, tmp_path):
    monkeypatch.setattr(
        STREAM.folder_paths,
        "get_output_directory",
        lambda: str(tmp_path),
        raising=False,
    )
    monkeypatch.setattr(
        STREAM.folder_paths,
        "get_save_image_path",
        lambda prefix, output_dir: (str(tmp_path), prefix, 0, "", prefix),
        raising=False,
    )
    monkeypatch.setattr(
        STREAM.model_management,
        "get_torch_device",
        lambda: torch.device("cpu"),
        raising=False,
    )
    monkeypatch.setattr(
        STREAM.model_management,
        "intermediate_device",
        lambda: torch.device("cpu"),
        raising=False,
    )
    monkeypatch.setattr(
        STREAM.model_management, "soft_empty_cache", lambda: None, raising=False
    )
    monkeypatch.setattr(
        STREAM.comfy.utils, "ProgressBar", DummyProgressBar, raising=False
    )
    monkeypatch.setattr(
        STREAM.comfy.utils,
        "get_tiled_scale_steps",
        lambda *args, **kwargs: 1,
        raising=False,
    )
    monkeypatch.setattr(
        STREAM.comfy.utils,
        "tiled_scale",
        lambda source, function, **kwargs: function(source),
        raising=False,
    )
    return tmp_path


def ffprobe(path):
    probe = shutil.which("ffprobe")
    if probe is None:
        pytest.skip("ffprobe is unavailable")
    result = subprocess.run(
        [
            probe,
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)["streams"]


def run_small_video(node, model, audio=None):
    return node.upscale_and_save(
        images=torch.rand(2, 8, 16, 3),
        upscale_model=model,
        target_width=16,
        target_height=8,
        frame_rate=2.0,
        tile_size=128,
        tile_overlap=0,
        seam_padding=2,
        filename_prefix="tutu_stream_test",
        encoder="libx264",
        crf=23,
        preset="veryfast",
        audio=audio,
    )


def test_stream_video_encodes_and_returns_comfy_preview(stream_environment):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is unavailable")
    node = STREAM.TutuStreamUpscaleVideo()
    model = IdentityUpscale()

    result = run_small_video(node, model)
    video_path = Path(result["result"][0])

    assert video_path.is_file()
    assert video_path.name == "tutu_stream_test_00001.mp4"
    assert (stream_environment / "tutu_stream_test_00001.png").is_file()
    assert result["ui"]["gifs"][0]["filename"] == video_path.name
    streams = ffprobe(video_path)
    video = next(stream for stream in streams if stream["codec_type"] == "video")
    assert (video["width"], video["height"]) == (16, 8)
    assert video["nb_frames"] == "2"
    assert model.to_calls[-1] == "cpu"


def test_stream_video_muxes_audio(stream_environment):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is unavailable")
    audio = {
        "waveform": torch.zeros(1, 1, 8000, dtype=torch.float16),
        "sample_rate": 8000,
    }

    result = run_small_video(STREAM.TutuStreamUpscaleVideo(), IdentityUpscale(), audio)
    video_path = Path(result["result"][0])

    assert video_path.name == "tutu_stream_test_00001-audio.mp4"
    stream_types = {stream["codec_type"] for stream in ffprobe(video_path)}
    assert stream_types == {"video", "audio"}
    assert not (stream_environment / "tutu_stream_test_00001.mp4").exists()


def test_rejects_invalid_tile_overlap():
    with pytest.raises(ValueError, match="overlap must be smaller"):
        STREAM.TutuStreamUpscaleVideo().upscale_and_save(
            images=torch.rand(1, 8, 16, 3),
            upscale_model=IdentityUpscale(),
            target_width=16,
            target_height=8,
            frame_rate=2.0,
            tile_size=128,
            tile_overlap=128,
            seam_padding=0,
            filename_prefix="unused",
            encoder="libx264",
            crf=23,
            preset="veryfast",
        )


def test_rejects_batched_audio_before_video_encode():
    audio = {"waveform": torch.zeros(2, 1, 8000), "sample_rate": 8000}

    with pytest.raises(ValueError, match="exactly one batch item"):
        run_small_video(STREAM.TutuStreamUpscaleVideo(), IdentityUpscale(), audio)


def test_nvenc_probe_failure_falls_back_cleanly(monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("ffmpeg", 20)

    monkeypatch.setattr(STREAM.subprocess, "run", timeout)

    assert STREAM.TutuStreamUpscaleVideo._nvenc_available("ffmpeg") is False


def test_encoder_failure_removes_partial_outputs(stream_environment, monkeypatch):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is unavailable")
    node = STREAM.TutuStreamUpscaleVideo()
    calls = 0

    def fail_on_second_frame(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated upscale failure")
        return torch.zeros(8, 16, 3, dtype=torch.uint8).numpy()

    monkeypatch.setattr(node, "_upscale_frame", fail_on_second_frame)

    with pytest.raises(RuntimeError, match="simulated upscale failure"):
        run_small_video(node, IdentityUpscale())

    assert list(stream_environment.glob("tutu_stream_test_*.mp4")) == []
    assert list(stream_environment.glob("tutu_stream_test_*.png")) == []


def test_process_start_failure_moves_model_back_to_cpu(stream_environment, monkeypatch):
    node = STREAM.TutuStreamUpscaleVideo()
    model = IdentityUpscale()

    def fail_to_start(*args, **kwargs):
        raise OSError("simulated process start failure")

    monkeypatch.setattr(STREAM.subprocess, "Popen", fail_to_start)

    with pytest.raises(OSError, match="simulated process start failure"):
        run_small_video(node, model)

    assert model.to_calls[-1] == "cpu"

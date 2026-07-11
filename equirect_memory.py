import logging
import math

import torch
import torch.nn.functional as F

try:
    import comfy.utils as comfy_utils
except ImportError:
    comfy_utils = None


logger = logging.getLogger("Tutu360VRTools")


class TutuEquirectSourceComposite:
    CATEGORY = "TUTU/360VR"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("composited",)
    FUNCTION = "composite"
    MAX_TEMP_PIXELS = 16_000_000

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "generated": ("IMAGE",),
                "source_equirect": ("IMAGE",),
                "outpaint_mask": ("MASK",),
                "tone_match": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05},
                ),
                "feather_px": (
                    "INT",
                    {"default": 12, "min": 0, "max": 256, "step": 1},
                ),
                "tone_equalize": (
                    "FLOAT",
                    {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05},
                ),
            },
            "optional": {"wrap_w": ("BOOLEAN", {"default": True})},
        }

    @staticmethod
    def _batch_slice(tensor, start, end, total):
        batch = tensor.shape[0]
        if batch >= total:
            return tensor[start:end]
        if batch == 1:
            return tensor.expand(end - start, *tensor.shape[1:])
        indices = torch.arange(start, end, device=tensor.device) % batch
        return tensor.index_select(0, indices)

    @staticmethod
    def _lowpass_equirect(image_chw, wrap_w=True):
        _, height, width = image_chw.shape
        small_h, small_w = min(64, height), min(128, width)
        small = F.interpolate(
            image_chw.unsqueeze(0), size=(small_h, small_w), mode="area"
        )
        kernel_w = max(3, (small_w // 8) | 1)
        kernel_h = max(3, (small_h // 6) | 1)
        width_mode = "circular" if wrap_w else "replicate"
        for _ in range(3):
            small = F.pad(
                small, [kernel_w // 2, kernel_w // 2, 0, 0], mode=width_mode
            )
            small = F.avg_pool2d(small, kernel_size=(1, kernel_w), stride=1)
            small = F.pad(
                small, [0, 0, kernel_h // 2, kernel_h // 2], mode="replicate"
            )
            small = F.avg_pool2d(small, kernel_size=(kernel_h, 1), stride=1)
        return F.interpolate(
            small, size=(height, width), mode="bilinear", align_corners=False
        ).squeeze(0)

    def composite(
        self,
        generated,
        source_equirect,
        outpaint_mask,
        tone_match,
        feather_px,
        tone_equalize=0.0,
        wrap_w=True,
    ):
        device = generated.device
        batch, height, width, channels = generated.shape
        chunk_frames = max(
            1, min(batch, self.MAX_TEMP_PIXELS // max(1, height * width))
        )
        logger.info(
            "TUTU source composite: %d frames %dx%d chunk=%d",
            batch,
            width,
            height,
            chunk_frames,
        )
        progress = comfy_utils.ProgressBar(4) if comfy_utils is not None else None
        source_equirect = source_equirect.to(device)
        outpaint_mask = outpaint_mask.to(device)

        def source_chunk(start, end):
            source = self._batch_slice(source_equirect, start, end, batch).float()
            if source.shape[1:3] != (height, width):
                source = F.interpolate(
                    source.permute(0, 3, 1, 2),
                    size=(height, width),
                    mode="bilinear",
                    align_corners=False,
                ).permute(0, 2, 3, 1)
            return source

        def content_chunk(start, end):
            mask = self._batch_slice(outpaint_mask, start, end, batch).float()
            if mask.shape[1:3] != (height, width):
                mask = F.interpolate(
                    mask.unsqueeze(1),
                    size=(height, width),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(1)
            return (1.0 - mask).clamp_(0.0, 1.0)

        if progress:
            progress.update(1)

        tone_a = torch.ones(channels, device=device, dtype=torch.float32)
        tone_b = torch.zeros(channels, device=device, dtype=torch.float32)
        if tone_match > 0.0:
            weight_sum = torch.zeros((), device=device, dtype=torch.float64)
            sum_generated = torch.zeros(
                channels, device=device, dtype=torch.float64
            )
            sum_source = torch.zeros(channels, device=device, dtype=torch.float64)
            sum_generated_sq = torch.zeros(
                channels, device=device, dtype=torch.float64
            )
            sum_generated_source = torch.zeros(
                channels, device=device, dtype=torch.float64
            )
            for start in range(0, batch, chunk_frames):
                end = min(start + chunk_frames, batch)
                gen = generated[start:end].float().reshape(-1, channels)
                source = source_chunk(start, end).reshape(-1, channels)
                weight = content_chunk(start, end).reshape(-1, 1)
                weight_sum += weight.sum(dtype=torch.float64)
                sum_generated += (weight * gen).sum(dim=0, dtype=torch.float64)
                sum_source += (weight * source).sum(dim=0, dtype=torch.float64)
                sum_generated_sq += (weight * gen * gen).sum(
                    dim=0, dtype=torch.float64
                )
                sum_generated_source += (weight * gen * source).sum(
                    dim=0, dtype=torch.float64
                )
            weight_sum = weight_sum.clamp(min=1e-6)
            mean_generated = sum_generated / weight_sum
            mean_source = sum_source / weight_sum
            variance = sum_generated_sq / weight_sum - mean_generated.square()
            covariance = (
                sum_generated_source / weight_sum
                - mean_generated * mean_source
            )
            gain = (covariance / variance.clamp(min=1e-8)).clamp(0.5, 2.0)
            offset = mean_source - gain * mean_generated
            valid = variance > 1e-8
            tone_a = torch.where(valid, gain, torch.ones_like(gain)).float()
            tone_b = torch.where(valid, offset, torch.zeros_like(offset)).float()
        if progress:
            progress.update(1)

        equalizer_gain = None
        if tone_equalize > 0.0:
            frame_sum = torch.zeros(
                (height, width, channels), device=device, dtype=torch.float32
            )
            content_sum = torch.zeros(
                (height, width), device=device, dtype=torch.float32
            )
            for start in range(0, batch, chunk_frames):
                end = min(start + chunk_frames, batch)
                gen = generated[start:end].float()
                if tone_match > 0.0:
                    corrected = gen * tone_a + tone_b
                    gen = torch.lerp(gen, corrected, float(tone_match)).clamp_(
                        0.0, 1.0
                    )
                frame_sum += gen.sum(dim=0)
                content_sum += content_chunk(start, end).sum(dim=0)
            mean_frame = (frame_sum / batch).permute(2, 0, 1)
            low_frequency = self._lowpass_equirect(mean_frame, wrap_w=wrap_w)
            content_mask = content_sum / batch
            row_weight = content_mask.sum(dim=-1)
            reference = (
                (low_frequency * content_mask.unsqueeze(0)).sum(dim=-1)
                / row_weight.clamp(min=1e-6)
            )
            covered = row_weight > (0.02 * width)
            if covered.any() and not covered.all():
                covered_indices = torch.where(covered)[0]
                nearest = covered_indices[
                    torch.argmin(
                        (
                            torch.arange(height, device=device).unsqueeze(1)
                            - covered_indices.unsqueeze(0)
                        ).abs(),
                        dim=1,
                    )
                ]
                reference = reference[:, nearest]
            if covered.any():
                equalizer_gain = (
                    reference.unsqueeze(-1) / low_frequency.clamp(min=1e-3)
                ).clamp(0.5, 2.0)
                equalizer_gain = 1.0 + (
                    equalizer_gain - 1.0
                ) * float(tone_equalize)
        if progress:
            progress.update(1)

        output = torch.empty_like(generated)
        equalizer_hwc = (
            equalizer_gain.permute(1, 2, 0).unsqueeze(0)
            if equalizer_gain is not None
            else None
        )
        for start in range(0, batch, chunk_frames):
            end = min(start + chunk_frames, batch)
            gen = generated[start:end].float()
            source = source_chunk(start, end)
            if tone_match > 0.0:
                corrected = gen * tone_a + tone_b
                gen = torch.lerp(gen, corrected, float(tone_match)).clamp_(0.0, 1.0)
            if equalizer_hwc is not None:
                gen = (gen * equalizer_hwc).clamp_(0.0, 1.0)

            mask = content_chunk(start, end).unsqueeze(1)
            if feather_px > 0:
                radius = int(feather_px)
                kernel = radius * 2 + 1
                mask = -F.max_pool2d(
                    -F.pad(mask, [radius, radius, 0, 0], mode="constant", value=1.0),
                    kernel_size=(1, kernel),
                    stride=1,
                )
                mask = -F.max_pool2d(
                    -F.pad(mask, [0, 0, radius, radius], mode="constant", value=1.0),
                    kernel_size=(kernel, 1),
                    stride=1,
                )
                mask = F.pad(
                    mask,
                    [radius, radius, 0, 0],
                    mode="circular" if wrap_w else "replicate",
                )
                mask = F.avg_pool2d(mask, kernel_size=(1, kernel), stride=1)
                mask = F.pad(mask, [0, 0, radius, radius], mode="replicate")
                mask = F.avg_pool2d(mask, kernel_size=(kernel, 1), stride=1)
            mask = mask.squeeze(1).unsqueeze(-1).clamp_(0.0, 1.0)
            composited = torch.lerp(gen, source, mask).clamp_(0.0, 1.0)
            output[start:end] = composited.to(generated.dtype)
        if progress:
            progress.update(1)
        return (output,)


class TutuEquirectImageLongitudeRoll:
    CATEGORY = "TUTU/360VR"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "roll"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "degrees": (
                    "FLOAT",
                    {"default": 180.0, "min": -360.0, "max": 360.0, "step": 1.0},
                ),
            },
            "optional": {"in_place": ("BOOLEAN", {"default": True})},
        }

    def roll(self, image, degrees, in_place=True):
        width = image.shape[2]
        if width <= 0:
            raise ValueError("Image width must be greater than zero")
        raw_shift = width * float(degrees) / 360.0
        shift = int(math.copysign(math.floor(abs(raw_shift) + 0.5), raw_shift))
        if in_place:
            if shift % width == 0:
                return (image,)
            with torch.no_grad():
                for frame in range(image.shape[0]):
                    image[frame : frame + 1].copy_(
                        torch.roll(image[frame : frame + 1], shifts=shift, dims=2)
                    )
            return (image,)
        return (torch.roll(image, shifts=shift, dims=2),)


NODE_CLASS_MAPPINGS = {
    "TutuEquirectSourceComposite": TutuEquirectSourceComposite,
    "TutuEquirectImageLongitudeRoll": TutuEquirectImageLongitudeRoll,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TutuEquirectSourceComposite": "TUTU Stream Equirect Source Composite",
    "TutuEquirectImageLongitudeRoll": "TUTU In-Place Longitude Roll",
}

import importlib.util
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TUTU = load_module("tutu_equirect_memory_tests", ROOT / "equirect_memory.py")


def test_in_place_longitude_roll_matches_torch_roll():
    image = torch.arange(2 * 4 * 8 * 3, dtype=torch.float32).reshape(2, 4, 8, 3)
    expected = torch.roll(image, shifts=4, dims=2)
    actual_input = image.clone()

    actual = TUTU.TutuEquirectImageLongitudeRoll().roll(
        actual_input, 180.0, True
    )[0]

    assert actual.data_ptr() == actual_input.data_ptr()
    torch.testing.assert_close(actual, expected)


def test_in_place_no_op_roll_keeps_original_buffer():
    image = torch.rand(3, 6, 12, 3)
    original = image.clone()
    node = TUTU.TutuEquirectImageLongitudeRoll()

    zero = node.roll(image, 0.0, True)[0]
    full_turn = node.roll(image, 360.0, True)[0]

    assert zero.data_ptr() == image.data_ptr()
    assert full_turn.data_ptr() == image.data_ptr()
    torch.testing.assert_close(image, original)


def test_negative_roll_uses_symmetric_rounding():
    image = torch.arange(1 * 2 * 10, dtype=torch.float32).reshape(1, 2, 10, 1)

    actual = TUTU.TutuEquirectImageLongitudeRoll().roll(
        image.clone(), -90.0, False
    )[0]

    torch.testing.assert_close(actual, torch.roll(image, shifts=-3, dims=2))


def test_source_composite_cycles_shorter_source_batches():
    generated = torch.zeros(5, 8, 16, 3)
    source = torch.stack(
        (torch.full((8, 16, 3), 0.25), torch.full((8, 16, 3), 0.75))
    )
    content_mask = torch.zeros(1, 8, 16)

    actual = TUTU.TutuEquirectSourceComposite().composite(
        generated,
        source,
        content_mask,
        tone_match=0.0,
        feather_px=0,
        tone_equalize=0.0,
        wrap_w=True,
    )[0]

    expected = source[torch.tensor([0, 1, 0, 1, 0])]
    torch.testing.assert_close(actual, expected)


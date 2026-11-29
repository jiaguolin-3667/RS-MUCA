import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]
# tests that load official pretrained encoder weights (needed only for training; not shipped in finalcode/)
_NEEDS_WEIGHTS = {"test_wrong_variant_is_an_error": "mit-b0", "test_incomplete_encoder_weights_are_an_error": "mit-b0",
                  "test_unreadable_weights_are_reported": "mit-b0",
                  "test_b2_student_loads_official_encoder_weights": "mit-b2",
                  "test_checkpointed_student_state_dict_loads_into_plain_model": "mit-b3"}


def pytest_collection_modifyitems(config, items):
    for it in items:
        d = _NEEDS_WEIGHTS.get(it.originalname)
        if d and not any((_ROOT / "pretrained" / d / f).is_file() for f in ("model.safetensors", "pytorch_model.bin")):
            it.add_marker(pytest.mark.skip(reason=f"needs pretrained/{d} weights (training only, see README section 3)"))

"""Step-count defaults follow the active model. No model is loaded; the engine object is bare.

    python tests/test_steps.py

Regression: the game recipes hardcoded steps=2, which dissolved the 1-step SDXS model into fog
(make_sprite returned a blob after 4 retries), while a 4-step LoRA model run at 2 steps smears.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from studio import models
from studio.engine import Engine


def engine_for(model_id):
    e = Engine.__new__(Engine)
    e.model = models.get(model_id)
    return e


def main():
    sdxs = engine_for("sdxs")
    assert sdxs.eff_steps() == 1, "no count means the model's own default"
    assert sdxs.eff_steps(2) == 1, "SDXS is 1-step; asking for 2 must clamp, not fog"
    assert sdxs.eff_steps(8) == 1

    hyper = engine_for("hyper-dreamshaper")
    assert hyper.eff_steps() == 4
    assert hyper.eff_steps(2) == 4, "never below the distilled step count"
    assert hyper.eff_steps(6) == 6, "asking for more is fine"

    turbo = engine_for("sd-turbo")
    assert turbo.eff_steps() == 2
    assert turbo.eff_steps(1) == 1
    assert turbo.eff_steps(4) == 4

    bare = Engine.__new__(Engine)
    bare.model = None
    assert bare.eff_steps() == 2, "no model loaded yet: historical default"
    assert bare.eff_steps(3) == 3

    print("test_steps: all assertions passed")


if __name__ == "__main__":
    main()

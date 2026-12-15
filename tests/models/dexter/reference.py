"""Answers of the release's own PyTorch model, for ninfer_dexter_real_test.

Run it in the environment of the release's server (github.com/Steelman-Labs/dexter, server/):

    uv run python reference.py --model MODEL_DIR --out DIR FIRE.npz...

A fire is one step's input as the release stores its parity fixtures
(server/tests/fixtures/parity/fire_*.npz). DIR receives the JPEGs and fires.json: the cursor
history, the task, and the model's answer in FP32 and as the release runs it on a GPU (BF16 with an
FP32 pointer head).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from dexter_model import inference
from dexter_server.config import CAPTURE_SIZES
from dexter_server.runner import Fire, ModelRunner

autocast = torch.autocast
select_outputs = inference.select_outputs


class Fp32Autocast(autocast):
    def __init__(self, device_type, dtype=None, enabled=True, **options):
        super().__init__(device_type, dtype=dtype, enabled=False, **options)


def read_fire(path: Path) -> Fire:
    raw = np.load(path, allow_pickle=True)
    return Fire(
        [bytes(jpeg) for jpeg in raw["JPEGS"][0]],
        raw["STATES"][0].tolist(),
        raw["OBS_TIMES"][0].tolist(),
        float(raw["INSTRUCTION_START"][0, 0]),
        raw["TASK"][0, 0].decode(),
    )


def answer(runner: ModelRunner, fire: Fire) -> dict:
    heads = {}

    def keep(config, x_t, batch, action_stats, auxiliary):
        heads["gesture"] = auxiliary.gesture[0].float().tolist()
        heads["status"] = auxiliary.status[0].float().tolist()
        heads["pointer"] = auxiliary.pointer.xy[0].float().tolist()
        return select_outputs(config, x_t, batch, action_stats, auxiliary)

    inference.select_outputs = keep
    result = runner.run(fire)
    return {**heads, "rows": np.asarray(result.actions).astype(float).tolist()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("fires", type=Path, nargs="+")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runner = ModelRunner.load(args.model, "cuda:0", CAPTURE_SIZES)
    fires = []
    for path in args.fires:
        fire = read_fire(path)
        names = []
        for name, jpeg in zip(("earlier", "newest"), fire.jpegs, strict=True):
            names.append(f"{path.stem}.{name}.jpg")
            (args.out / names[-1]).write_bytes(jpeg)
        fires.append({"name": path.stem, "jpegs": names, "prompt": fire.task + "\n",
                      "states": fire.states, "times": fire.times, "bf16": answer(runner, fire)})
    torch.autocast = Fp32Autocast
    runner.backend.policy.float()
    for path, record in zip(args.fires, fires, strict=True):
        record["fp32"] = answer(runner, read_fire(path))
    (args.out / "fires.json").write_text(json.dumps(fires))


if __name__ == "__main__":
    main()

# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Serve the custom bookshelf checkpoint over private local NPZ request files."""

import argparse
import json
import numpy as np
import os
import time
from pathlib import Path


def main():
    """Load the trained model once and infer only from supplied observations."""
    from openpi import transforms
    from openpi.models.pi0_config import Pi0Config
    from openpi.policies import policy_config
    from openpi.shared import normalize
    from openpi.training import config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--instruction", required=True)
    args = parser.parse_args()
    spec_path = args.checkpoint / "contact_spec.json"
    spec = json.loads(spec_path.read_text()) if spec_path.exists() else dict(joint_delta_mask=None)
    mask = spec["joint_delta_mask"]
    action_transforms = (
        transforms.Group(inputs=[transforms.DeltaActions(mask)], outputs=[transforms.AbsoluteActions(mask)])
        if mask is not None
        else transforms.Group()
    )
    model = Pi0Config(
        pi05=True,
        action_dim=32,
        action_horizon=48,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
    )
    train_config = config.TrainConfig(
        name="pi05_library_smoke",
        model=model,
        data=config.SimpleDataConfig(repo_id="library-pilot", data_transforms=lambda _: action_transforms),
    )
    policy = policy_config.create_trained_policy(
        train_config, args.checkpoint, norm_stats=normalize.load(args.checkpoint / "assets" / "library-pilot")
    )
    (args.directory / "ready.json").write_text(json.dumps(dict(checkpoint=str(args.checkpoint))))
    index = 0
    while not (args.directory / "stop").exists():
        request = args.directory / f"request-{index:06d}.npz"
        if not request.exists():
            time.sleep(0.01)
            continue
        with np.load(request, allow_pickle=False) as source:
            assert set(source.files) == {"state", "shelf_a", "shelf_b"}
            sample = dict(
                state=source["state"],
                prompt=args.instruction,
                image={
                    "base_0_rgb": source["shelf_a"],
                    "left_wrist_0_rgb": source["shelf_b"],
                    "right_wrist_0_rgb": np.zeros_like(source["shelf_a"]),
                },
                image_mask={"base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_, "right_wrist_0_rgb": np.False_},
            )
        started = time.perf_counter()
        actions = np.asarray(policy.infer(sample)["actions"])[..., :29]
        assert actions.shape == (48, 29) and np.isfinite(actions).all()
        temporary = args.directory / "response-tmp.npz"
        np.savez(temporary, actions=actions, inference_s=time.perf_counter() - started)
        os.replace(temporary, args.directory / f"response-{index:06d}.npz")
        print(f"[pi05] request={index} completed", flush=True)
        index += 1


if __name__ == "__main__":
    main()

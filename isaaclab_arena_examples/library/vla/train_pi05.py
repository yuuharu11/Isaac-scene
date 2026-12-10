# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run an isolated OpenPI JAX LoRA smoke experiment on the bookshelf pilot."""

import argparse
import importlib
import json
import numpy as np
import shutil
import sys
import time
from pathlib import Path

from isaaclab_arena_examples.library.vla.pi05_dataset import LibraryPi05Dataset


def run(args):
    """Configure official OpenPI training with an explicit local HDF5 dataset hook.

    Args:
        args: Parsed command-line options.
    """
    sys.path.insert(0, str(Path(args.openpi_dir).resolve()))
    from openpi import transforms
    from openpi.models.pi0_config import Pi0Config
    from openpi.shared import normalize
    from openpi.training import config, data_loader, optimizer, weight_loaders

    dataset_path = Path(args.dataset_dir).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    action_spec = json.loads((dataset_path / "dataset.json").read_text()).get(
        "action_spec", dict(joint_delta_mask=None)
    )
    mask = action_spec["joint_delta_mask"]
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
    repo_id = "library-pilot"
    asset_dir = output / "assets" / "pi05_library_smoke" / repo_id
    asset_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(dataset_path / "norm_stats.json", asset_dir / "norm_stats.json")
    train_config = config.TrainConfig(
        name="pi05_library_smoke",
        exp_name=args.experiment,
        model=model,
        data=config.SimpleDataConfig(
            repo_id=repo_id,
            data_transforms=lambda _: action_transforms,
            base_config=config.DataConfig(norm_stats=normalize.load(asset_dir)),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        freeze_filter=model.get_freeze_filter(),
        ema_decay=None,
        batch_size=args.batch_size,
        num_workers=0,
        num_train_steps=args.steps,
        log_interval=1,
        save_interval=args.save_interval,
        wandb_enabled=False,
        assets_base_dir=str(output / "assets"),
        checkpoint_base_dir=str(output / "checkpoints"),
        lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=10, decay_steps=max(args.steps, 11)),
        policy_metadata={"purpose": "pipeline_smoke_only", "action_hz": 240, "observation_hz": 20},
    )
    original_factory = data_loader.create_torch_dataset

    def local_dataset(data_config, action_horizon, model_config):
        if data_config.repo_id == repo_id:
            return LibraryPi05Dataset(dataset_path / "dataset.json", action_horizon)
        return original_factory(data_config, action_horizon, model_config)

    data_loader.create_torch_dataset = local_dataset
    try:
        loader = data_loader.create_data_loader(train_config, num_batches=1)
        observation, actions = next(iter(loader))
        report = dict(
            stage="real_dataset_model_input_verified",
            state_shape=list(observation.state.shape),
            action_shape=list(actions.shape),
            token_shape=list(observation.tokenized_prompt.shape),
            samples=len(LibraryPi05Dataset(dataset_path / "dataset.json")),
            steps_requested=args.steps,
            trained=False,
            physics_replay_verified=False,
        )
        (output / "input_validation.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
        if args.mode == "train":
            trainer = importlib.import_module("scripts.train")
            trainer.init_logging()
            trainer.main(train_config)
            (train_config.checkpoint_dir / str(args.steps - 1) / "contact_spec.json").write_text(
                json.dumps(action_spec, indent=2) + "\n"
            )
            report.update(stage="smoke_training_completed", trained=True)
            (output / "training_result.json").write_text(json.dumps(report, indent=2) + "\n")
        elif args.mode == "infer":
            from openpi.policies import policy_config

            checkpoint = Path(args.checkpoint) if args.checkpoint else train_config.checkpoint_dir / str(args.steps - 1)
            policy = policy_config.create_trained_policy(train_config, checkpoint)
            sample = LibraryPi05Dataset(dataset_path / "dataset.json")[0]
            sample.pop("actions")
            durations = []
            for _ in range(2):
                started = time.perf_counter()
                prediction = np.asarray(policy.infer(sample)["actions"])[..., :29]
                durations.append(time.perf_counter() - started)
                assert prediction.shape == (48, 29) and np.isfinite(prediction).all()
            np.save(output / "inference_actions.npy", prediction)
            (output / "inference_validation.json").write_text(
                json.dumps(
                    dict(
                        checkpoint=str(checkpoint),
                        finite=True,
                        action_shape=list(prediction.shape),
                        first_call_s=durations[0],
                        warm_call_s=durations[1],
                        physics_replay_verified=False,
                    ),
                    indent=2,
                )
                + "\n"
            )
    finally:
        data_loader.create_torch_dataset = original_factory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openpi-dir", required=True)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", choices=("check", "train", "infer"), default="check")
    parser.add_argument("--experiment", default="pilot-smoke-001")
    parser.add_argument("--checkpoint", help="Read an explicit checkpoint during inference without writing to it.")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--save-interval", type=int, default=50)
    args = parser.parse_args()
    assert args.steps > 10 and args.batch_size > 0
    run(args)

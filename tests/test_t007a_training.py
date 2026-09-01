"""Targeted CPU tests for T007-A configuration and resume contracts."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

import torch

from reid_fbh.data import make_more_transform
from reid_fbh.training.checkpoint import (
    capture_rng_state,
    load_training_checkpoint,
    restore_rng_state,
    save_training_checkpoint,
)
from reid_fbh.training.config import (
    config_fingerprint,
    load_baseline_config,
    validate_baseline_config,
)
from reid_fbh.training.engine import compact_metrics, create_optimizer, train_one_epoch
from reid_fbh.training.runtime import protocol_fingerprint, seed_everything


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "more" / "deit_small_global_baseline.yml"


class FrozenBaselineConfigTestCase(unittest.TestCase):
    def load(self):
        return load_baseline_config(CONFIG_PATH, PROJECT_ROOT)

    def test_frozen_baseline_passes_and_has_expected_recipe(self) -> None:
        cfg = self.load()
        checks = validate_baseline_config(cfg)
        self.assertTrue(all(checks.values()))
        self.assertEqual(cfg.MODEL.TRANSFORMER_TYPE, "deit_small_patch16_224_TransReID")
        self.assertEqual(list(cfg.INPUT.PIXEL_MEAN), [0.5, 0.5, 0.5])
        self.assertEqual(cfg.INPUT.RE_PROB, 0.8)
        self.assertEqual(cfg.SOLVER.IMS_PER_BATCH, 64)
        self.assertEqual(cfg.DATALOADER.NUM_INSTANCE, 4)

    def test_forbidden_scope_change_is_rejected(self) -> None:
        cfg = self.load()
        cfg.defrost()
        cfg.MODEL.JPM = True
        cfg.freeze()
        with self.assertRaisesRegex(ValueError, "global_only"):
            validate_baseline_config(cfg)

    def test_resolved_seed_changes_config_fingerprint(self) -> None:
        cfg = self.load()
        original = config_fingerprint(cfg)
        cfg.defrost()
        cfg.SOLVER.SEED = 43
        cfg.freeze()
        self.assertNotEqual(original, config_fingerprint(cfg))
        validate_baseline_config(cfg)

    def test_optimizer_preserves_upstream_bias_rule(self) -> None:
        cfg = self.load()
        model = torch.nn.Linear(3, 2, bias=True)
        optimizer = create_optimizer(cfg, model)
        groups = {
            next(name for name, parameter in model.named_parameters() if parameter is group["params"][0]): group
            for group in optimizer.param_groups
        }
        self.assertEqual(groups["weight"]["lr"], 0.005)
        self.assertEqual(groups["bias"]["lr"], 0.005)
        self.assertEqual(groups["weight"]["weight_decay"], 0.0001)
        self.assertEqual(groups["bias"]["weight_decay"], 0.0001)

    def test_t007_transform_values_reach_torchvision_operations(self) -> None:
        transform = make_more_transform(
            train=True,
            pixel_mean=(0.5, 0.5, 0.5),
            pixel_std=(0.5, 0.5, 0.5),
            flip_probability=0.5,
            random_erasing_probability=0.8,
            padding=10,
        )
        normalize = next(
            operation
            for operation in transform.transforms
            if isinstance(operation, torch.nn.Module) and operation.__class__.__name__ == "Normalize"
        )
        erasing = next(
            operation
            for operation in transform.transforms
            if operation.__class__.__name__ == "RandomErasing"
        )
        self.assertEqual(tuple(normalize.mean), (0.5, 0.5, 0.5))
        self.assertEqual(tuple(normalize.std), (0.5, 0.5, 0.5))
        self.assertEqual(erasing.p, 0.8)


class CheckpointResumeTestCase(unittest.TestCase):
    def make_components(self):
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        inputs = torch.tensor([[1.0, 2.0]])
        loss = model(inputs).sum()
        loss.backward()
        optimizer.step()
        scheduler.step()
        return model, optimizer, scheduler, scaler

    def test_checkpoint_restores_all_training_and_rng_state(self) -> None:
        seed_everything(123)
        model, optimizer, scheduler, scaler = self.make_components()
        saved_parameters = {
            name: value.detach().clone() for name, value in model.state_dict().items()
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resume.pt"
            save_training_checkpoint(
                path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                completed_epoch=7,
                global_step=99,
                best_metric={"epoch": 5, "query_weighted_mAP": 0.4},
                config_sha256="a" * 64,
                protocol_sha256="b" * 64,
                experiment_id="S002",
                git={"commit": "abc", "dirty": False},
            )
            expected_python = random.random()
            expected_torch = torch.rand(3)
            for parameter in model.parameters():
                parameter.data.zero_()
            random.seed(999)
            torch.manual_seed(999)

            checkpoint = load_training_checkpoint(
                path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                expected_config_sha256="a" * 64,
                expected_protocol_sha256="b" * 64,
                expected_experiment_id="S002",
            )
            self.assertEqual(checkpoint["completed_epoch"], 7)
            self.assertEqual(checkpoint["global_step"], 99)
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, saved_parameters[name]))
            self.assertEqual(random.random(), expected_python)
            self.assertTrue(torch.equal(torch.rand(3), expected_torch))

    def test_checkpoint_rejects_config_or_protocol_mismatch(self) -> None:
        model, optimizer, scheduler, scaler = self.make_components()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resume.pt"
            save_training_checkpoint(
                path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                completed_epoch=1,
                global_step=2,
                best_metric={"epoch": 0, "query_weighted_mAP": 0.1},
                config_sha256="a",
                protocol_sha256="b",
                experiment_id="S002",
                git={},
            )
            with self.assertRaisesRegex(ValueError, "config_sha256"):
                load_training_checkpoint(
                    path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    expected_config_sha256="wrong",
                    expected_protocol_sha256="b",
                    expected_experiment_id="S002",
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA map-location regression")
    def test_restore_accepts_cpu_rng_state_moved_to_cuda_by_map_location(self) -> None:
        state = capture_rng_state()
        state["torch_cpu"] = state["torch_cpu"].cuda()
        state["torch_cuda"] = [device_state.cuda() for device_state in state["torch_cuda"]]
        restore_rng_state(state)


class TrainingLoopTestCase(unittest.TestCase):
    def test_one_cpu_step_updates_model_and_reports_finite_losses(self) -> None:
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = torch.nn.Linear(3, 4)
                self.classifier = torch.nn.Linear(4, 2)

            def forward(self, images, label=None):
                features = self.encoder(images)
                return self.classifier(features), features

        def metric_loss(features, labels):
            loss = features.square().mean()
            zeros = torch.zeros(len(features))
            return loss, zeros, zeros

        cfg = load_baseline_config(CONFIG_PATH, PROJECT_ROOT)
        model = TinyModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        before = model.encoder.weight.detach().clone()
        report, global_step = train_one_epoch(
            model=model,
            loader=[
                {
                    "images": torch.tensor(
                        [[1.0, 0.0, -1.0], [0.0, 1.0, 1.0]], dtype=torch.float32
                    ),
                    "pids": torch.tensor([0, 1]),
                }
            ],
            optimizer=optimizer,
            scaler=scaler,
            triplet_loss=metric_loss,
            device=torch.device("cpu"),
            cfg=cfg,
            epoch=1,
            global_step=7,
            log_period=0,
        )
        self.assertEqual(global_step, 8)
        self.assertEqual(report["steps"], 1)
        self.assertTrue(torch.isfinite(torch.tensor(report["total_loss"])))
        self.assertFalse(torch.equal(before, model.encoder.weight.detach()))


class ProtocolAndReportTestCase(unittest.TestCase):
    def test_protocol_fingerprint_changes_with_manifest_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = []
            for pair in range(1, 7):
                pair_root = root / f"pair{pair:02d}"
                pair_root.mkdir()
                for name in (
                    "train.txt",
                    "dev_query.txt",
                    "dev_gallery.txt",
                    "official_query.txt",
                    "official_gallery.txt",
                ):
                    path = pair_root / name
                    path.write_text(f"pair{pair}/{name}\n", encoding="utf-8")
                    files.append(path)
            before = protocol_fingerprint(root)
            files[0].write_text("changed\n", encoding="utf-8")
            self.assertNotEqual(before, protocol_fingerprint(root))

    def test_protocol_fingerprint_is_independent_of_checkout_line_endings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            roots = [
                Path(directory) / "lf_checkout" / "protocol",
                Path(directory) / "crlf_checkout" / "protocol",
            ]
            for root, newline in zip(roots, (b"\n", b"\r\n")):
                for pair in range(1, 7):
                    pair_root = root / f"pair{pair:02d}"
                    pair_root.mkdir(parents=True)
                    for name in (
                        "train.txt",
                        "dev_query.txt",
                        "dev_gallery.txt",
                        "official_query.txt",
                        "official_gallery.txt",
                    ):
                        (pair_root / name).write_bytes(
                            f"pair{pair}/{name}".encode("utf-8") + newline
                        )
                (root.parent / f"{root.name}.json").write_bytes(
                    b'{"protocol":"same"}' + newline
                )
            self.assertEqual(
                protocol_fingerprint(roots[0]),
                protocol_fingerprint(roots[1]),
            )

    def test_compact_metrics_keeps_aggregations_but_drops_query_rows(self) -> None:
        compact = compact_metrics(
            {
                "metric": "cosine",
                "expected_pairs": [1],
                "pairs": {
                    "pair01": {
                        "num_queries": 1,
                        "num_gallery": 2,
                        "rank1": 1.0,
                        "mAP": 1.0,
                        "queries": [{"query_index": 0}],
                    }
                },
                "query_weighted": {"rank1": 1.0, "mAP": 1.0},
                "macro": {"rank1": 1.0, "mAP": 1.0},
            }
        )
        self.assertNotIn("queries", compact["pairs"]["pair01"])
        self.assertEqual(compact["query_weighted"]["mAP"], 1.0)
        self.assertEqual(compact["macro"]["mAP"], 1.0)


if __name__ == "__main__":
    unittest.main()

"""Small CPU-only tests for the frozen S001 setup helpers."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from reid_fbh.experiments import select_dev_smoke_indices, validate_t006_smoke_config


def namespace(**values):
    return SimpleNamespace(**values)


class FrozenSmokeConfigTestCase(unittest.TestCase):
    def make_cfg(self):
        return namespace(
            MODEL=namespace(
                NAME="transformer",
                TRANSFORMER_TYPE="deit_small_patch16_224_TransReID",
                STRIDE_SIZE=[16, 16],
                PRETRAIN_CHOICE="imagenet",
                NECK="bnneck",
                JPM=False,
                SIE_CAMERA=False,
                SIE_VIEW=False,
                ID_LOSS_TYPE="softmax",
                IF_LABELSMOOTH="on",
                METRIC_LOSS_TYPE="triplet",
            ),
            INPUT=namespace(SIZE_TRAIN=[256, 128], SIZE_TEST=[256, 128]),
            DATALOADER=namespace(NUM_INSTANCE=2, SAMPLER="softmax_triplet"),
            SOLVER=namespace(IMS_PER_BATCH=4, OPTIMIZER_NAME="Adam"),
            TEST=namespace(RE_RANKING=False),
        )

    def test_frozen_global_configuration_passes(self) -> None:
        checks = validate_t006_smoke_config(self.make_cfg())
        self.assertTrue(all(checks.values()))

    def test_forbidden_jpm_is_rejected(self) -> None:
        cfg = self.make_cfg()
        cfg.MODEL.JPM = True
        with self.assertRaisesRegex(ValueError, "jpm_disabled"):
            validate_t006_smoke_config(cfg)

    def test_batch_without_negative_identity_is_rejected(self) -> None:
        cfg = self.make_cfg()
        cfg.SOLVER.IMS_PER_BATCH = 2
        with self.assertRaisesRegex(ValueError, "pk_has_negative"):
            validate_t006_smoke_config(cfg)


class DevSubsetTestCase(unittest.TestCase):
    def test_two_shared_pids_are_selected_for_every_pair(self) -> None:
        query = []
        gallery = []
        for pair_id in (1, 2):
            for pid in (100 + pair_id, 900 + pair_id):
                query.extend(
                    [
                        namespace(pair_id=pair_id, original_pid=pid),
                        namespace(pair_id=pair_id, original_pid=pid),
                    ]
                )
                gallery.extend(
                    [
                        namespace(pair_id=pair_id, original_pid=pid),
                        namespace(pair_id=pair_id, original_pid=pid),
                    ]
                )
        selected = select_dev_smoke_indices(
            query, gallery, expected_pairs=(1, 2), images_per_side=2
        )
        self.assertEqual(len(selected["query_indices"]), 8)
        self.assertEqual(len(selected["gallery_indices"]), 8)
        self.assertEqual(selected["pairs"]["pair01"]["pids"], [101, 901])
        self.assertEqual(selected["pairs"]["pair02"]["pids"], [102, 902])

    def test_pair_without_gallery_positive_is_rejected(self) -> None:
        query = [namespace(pair_id=1, original_pid=10)]
        gallery = [namespace(pair_id=1, original_pid=11)]
        with self.assertRaisesRegex(ValueError, "shared dev PIDs"):
            select_dev_smoke_indices(query, gallery, expected_pairs=(1,))

    def test_single_identity_subset_is_rejected_as_trivial(self) -> None:
        query = [namespace(pair_id=1, original_pid=10)]
        gallery = [namespace(pair_id=1, original_pid=10)]
        with self.assertRaisesRegex(ValueError, "need 2"):
            select_dev_smoke_indices(query, gallery, expected_pairs=(1,))


if __name__ == "__main__":
    unittest.main()

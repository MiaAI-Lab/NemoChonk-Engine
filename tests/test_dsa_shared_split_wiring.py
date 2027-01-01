import pathlib
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]


def compact(text):
    return "".join(text.split())


class DsaSharedSplitWiringTest(unittest.TestCase):
    def test_non_fused_split_calls_use_overlaid_slots(self):
        source = compact((ROOT / "src" / "engine.cu").read_text())
        cases = (
            (
                "MTP step",
                """
                emit_mtp_dev_kernels_flash_tp(
                    B_d, long_ctx, scratch_.d_smqa_lane_batch + draft_depth,
                    use_pca, d_plan8,
                    &dsa_shared_split_slot_ptr(scratch_.d_dsa_shared_plan, draft_depth)->split);
                """,
                1,
            ),
            (
                "MTP chain",
                """
                emit_mtp_dev_kernels_flash_tp(
                    B_d, long_ctx, scratch_.d_smqa_lane_batch + d_abs,
                    use_pca, d_plan8,
                    &dsa_shared_split_slot_ptr(scratch_.d_dsa_shared_plan, d_abs)->split);
                """,
                1,
            ),
            (
                "trunk verify",
                """
                emit_trunk_dev_kernels_flash_tp(
                    B, max_rows, total_rows, long_ctx,
                    scratch_.d_smqa_lane_batch + Scratchpad::SMQA_TRUNK_SLOT,
                    d_plan8,
                    &dsa_shared_split_slot_ptr(
                        scratch_.d_dsa_shared_plan, Scratchpad::SMQA_TRUNK_SLOT)->split);
                """,
                1,
            ),
            (
                "forward-trunk warmup and capture",
                """
                emit_trunk_dev_kernels_flash_tp(
                    num_lanes, max_rows, total_rows, long_ctx,
                    scratch_.d_smqa_lane_batch + Scratchpad::SMQA_TRUNK_SLOT,
                    nullptr,
                    &dsa_shared_split_slot_ptr(
                        scratch_.d_dsa_shared_plan, Scratchpad::SMQA_TRUNK_SLOT)->split);
                """,
                2,
            ),
        )
        for name, call, expected_count in cases:
            with self.subTest(site=name):
                self.assertEqual(source.count(compact(call)), expected_count)


if __name__ == "__main__":
    unittest.main()

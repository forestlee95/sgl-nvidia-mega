# SPDX-License-Identifier: Apache-2.0
"""K3.1 expert grids on a device with fewer SMs than GB300: device_grids() keeps the
GB300 tables' free SMs, and every grid stays inside the range the experts kernel
asserts (MAX_CTAS // 2 <= grid <= MAX_CTAS)."""
import unittest

B300_SMS = 148


class B300Grids(unittest.TestCase):
    def setUp(self):
        try:
            from sgl_nvidia_mega.kimi_k31.sm103.k3.moe import experts_runtime
        except ImportError as error:  # CuTe DSL / SGLang absent on this runner
            self.skipTest(str(error))
        self.rt = experts_runtime

    def test_b300_grids_stay_in_the_kernel_range(self):
        rt = self.rt
        floor = rt.MAX_CTAS // 2
        for tp in rt.GB300_GRIDS:
            default, table = rt.device_grids(tp, B300_SMS)
            for batch, grid in [("default", default), *sorted(table.items())]:
                with self.subTest(tp=tp, batch=batch):
                    self.assertGreaterEqual(grid, floor)
                    self.assertLessEqual(grid, rt.MAX_CTAS)

    def test_tp8_b5_and_b6_are_raised_to_the_floor(self):
        # GB300's 128 CTAs minus the 4 SMs a B300 lacks is 124, below the floor.
        rt = self.rt
        _, table = rt.device_grids(8, B300_SMS)
        self.assertEqual((table[5], table[6]), (rt.MAX_CTAS // 2,) * 2)

    def test_gb300_grids_are_the_tables(self):
        rt = self.rt
        for tp, (default, spec) in rt.GB300_GRIDS.items():
            with self.subTest(tp=tp):
                self.assertEqual(
                    rt.device_grids(tp, rt.GB300_SMS), (default, rt.batch_table(spec))
                )


if __name__ == "__main__":
    unittest.main()

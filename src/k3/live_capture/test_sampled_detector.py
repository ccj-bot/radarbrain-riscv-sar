"""A slow detector must never stall the imager or read a recycled raster."""
from contextlib import ExitStack
import io
import json
from threading import Event
import unittest

import numpy as np
from sampled_detector import SampledDetector


class SampledDetectorTest(unittest.TestCase):
    def test_frame_identity_with_busy_worker_and_reused_image(self):
        gate = Event()

        class Detector:
            def input_plan(self, image, encoding, rotation):
                return self

            def new_tensor(self):
                return np.zeros(1, 'u1')

            def prepare(self, image, tensor):
                if not gate.wait(5):
                    raise TimeoutError('imager waited for detector')
                tensor[0] = image[0, 0]

            def detect(self, tensor, plan):
                return [int(tensor[0])], (0., 0.)

        gray = np.zeros((2, 2), 'u1')
        log = io.StringIO()
        with ExitStack() as stack:
            d = SampledDetector(stack, Detector(), gray, 'gray', 2, log)
            try:
                states = []
                for i in range(7):
                    gray.fill(i+10)
                    states.append(d.offer(i, gray))
                self.assertEqual(states, ['submitted', 'not_selected']*3 + ['busy'])
            finally:
                gate.set()
            d.finish()
            gray.fill(18)
            self.assertEqual(d.offer(8, gray), 'submitted')
            d.finish()
        results = [json.loads(line) for line in log.getvalue().splitlines()]
        self.assertEqual([(r['index'], r['boxes']) for r in results], [(0, [10]), (2, [12]), (4, [14]), (8, [18])])
        self.assertEqual(d.busy_skips, 1)


if __name__ == '__main__':
    unittest.main()

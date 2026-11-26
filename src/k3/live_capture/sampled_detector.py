"""Detect on selected live gray frames; the imager keeps ownership of its reusable raster."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import time


class SampledDetector:
    def __init__(self, stack, det, gray, encoding, stride, log):
        self.det, self.stride, self.log = det, stride, log
        self.plan = det.input_plan(gray, encoding, 90)
        self.tensors = [det.new_tensor() for _ in range(3)]
        self.tensors[0].fill(0)
        for _ in range(2):
            det.detect(self.tensors[0], self.plan)
        self.prep = stack.enter_context(ThreadPoolExecutor(1, thread_name_prefix='sampled-input'))
        self.worker = stack.enter_context(ThreadPoolExecutor(1, thread_name_prefix='sampled-yolo'))
        self.free = deque(range(len(self.tensors)))
        self.pending = deque()
        self.rows = []
        self.busy_skips = 0

    def offer(self, index, gray, *, owned=None):
        if index % self.stride:
            return 'not_selected'
        while self.pending and self.pending[0][0].done():
            self._release_first()
        # Overlap CPU preprocessing with inference on distinct tensors. If all
        # three are owned, preserve the full-rate imager and report this ID as busy.
        if not self.free:
            self.busy_skips += 1
            return 'busy'
        image = gray.copy() if owned is None else owned
        slot = self.free.popleft()
        tensor = self.tensors[slot]
        ready = self.prep.submit(self._prepare, image, tensor)
        self.pending.append((self.worker.submit(self._detect, index, tensor, ready), slot))
        return 'submitted'

    def _prepare(self, image, tensor):
        begin = time.monotonic_ns()
        self.plan.prepare(image, tensor)
        return (time.monotonic_ns()-begin)/1e6

    def _detect(self, index, tensor, ready):
        prepare_ms = ready.result()
        boxes, (network, decode) = self.det.detect(tensor, self.plan)
        row = dict(index=index, done_monotonic_ns=time.monotonic_ns(), boxes=boxes,
                   prepare_ms=prepare_ms, network_ms=network, decode_ms=decode)
        self.rows.append(row)
        self.log.write(json.dumps(row)+'\n')

    def _release_first(self):
        task, slot = self.pending.popleft()
        task.result()
        self.free.append(slot)

    def finish(self):
        while self.pending:
            self._release_first()

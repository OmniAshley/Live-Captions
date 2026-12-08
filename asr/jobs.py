"""Bounded final-job queue and replaceable previews with observable drops."""
from collections import deque
import logging
from threading import Condition

log = logging.getLogger(__name__)


class JobMailbox:
    def __init__(self, max_finals=8):
        if max_finals < 1:
            raise ValueError("max_finals must be positive")
        self.condition = Condition()
        self.finals = deque()
        self.latest_preview = None
        self.max_finals = max_finals
        self.dropped_finals = 0
        self.closed = False
        self.last_final_id = -1

    def submit(self, job, block=False):
        if job.stage not in ("final", "preview"):
            raise ValueError(f"Unknown job stage: {job.stage}")
        with self.condition:
            while block and job.stage == "final" and len(self.finals) >= self.max_finals and not self.closed:
                self.condition.wait()
            if self.closed:
                return False
            if job.stage == "final":
                if len(self.finals) >= self.max_finals:
                    dropped = self.finals.popleft()
                    self.dropped_finals += 1
                    log.warning("Queue full: dropped final #%s; total=%s. Inference is behind playback.",
                                dropped.utterance_id, self.dropped_finals)
                self.finals.append(job)
                self.last_final_id = max(self.last_final_id, job.utterance_id)
                if self.latest_preview and self.latest_preview.utterance_id <= self.last_final_id:
                    self.latest_preview = None
            elif job.utterance_id > self.last_final_id:
                self.latest_preview = job
            else:
                return False
            self.condition.notify_all()
            return True

    def receive(self):
        with self.condition:
            while not self.finals and self.latest_preview is None and not self.closed:
                self.condition.wait()
            if self.finals:
                result = self.finals.popleft()
                self.condition.notify_all()
                return result
            if self.latest_preview is not None:
                result, self.latest_preview = self.latest_preview, None
                return result
            return None

    def close(self, discard=False):
        with self.condition:
            self.closed = True
            if discard:
                self.finals.clear()
                self.latest_preview = None
            self.condition.notify_all()

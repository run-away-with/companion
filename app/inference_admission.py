from contextlib import contextmanager
from threading import Condition
from time import monotonic

from app.contracts import ModelFailure


class InferenceAdmission:
    def __init__(self, slots: int):
        self.slots = slots
        self.condition = Condition()
        self.foreground_active = 0
        self.background_active = False
        self.closed = False

    def try_foreground(self) -> bool:
        with self.condition:
            if self.closed or self.foreground_active + self.background_active >= self.slots:
                return False
            self.foreground_active += 1
            return True

    def finish_foreground(self):
        with self.condition:
            self.foreground_active -= 1
            self.condition.notify_all()

    @contextmanager
    def background(self, deadline: float):
        with self.condition:
            while not self.closed and (self.foreground_active or self.background_active):
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise ModelFailure("admission", "timeout")
                self.condition.wait(remaining)
            if self.closed:
                raise ModelFailure("admission", "closed")
            if monotonic() >= deadline:
                raise ModelFailure("admission", "timeout")
            self.background_active = True
        try:
            yield
        finally:
            with self.condition:
                self.background_active = False
                self.condition.notify_all()

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()

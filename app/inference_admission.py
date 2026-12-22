from contextlib import contextmanager
from threading import Condition
from time import monotonic

from app.contracts import ModelFailure


class InferenceAdmission:
    def __init__(self, slots: int, observer=None):
        self.slots = slots
        self.condition = Condition()
        self.foreground_active = 0
        self.background_active = False
        self.closed = False
        self.observer = observer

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
    def background(self, deadline: float, *, category: str = "background",
                   label: str | None = None, detail: str = "", turn_id: str | None = None):
        observer = self.observer
        call_id = None
        if observer is not None:
            call_id = observer.begin_call(
                category, label, detail, turn_id, status="waiting",
            )
        settled = False

        def settle(ok: bool, note: str | None = None):
            nonlocal settled
            if call_id is not None and observer is not None and not settled:
                settled = True
                observer.end_call(call_id, ok=ok, detail=note)

        acquired = False
        try:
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
                acquired = True
            if call_id is not None and observer is not None:
                observer.mark_call_running(call_id)
            try:
                yield
            except BaseException:
                settle(False, "后台调用中断")
                raise
            else:
                settle(True)
        except ModelFailure as error:
            settle(False, f"调度受限：{error.category}")
            raise
        finally:
            if acquired:
                with self.condition:
                    self.background_active = False
                    self.condition.notify_all()

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()

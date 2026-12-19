from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic
from unittest import TestCase

from app.contracts import ModelFailure
from app.inference_admission import InferenceAdmission


class InferenceAdmissionTests(TestCase):
    def test_background_shares_one_permit_and_yields_to_foreground(self):
        admission = InferenceAdmission(2)
        start = Event()

        def background_probe():
            start.set()
            with admission.background(monotonic() + 2):
                return True

        with ThreadPoolExecutor(max_workers=1) as pool:
            with admission.background(monotonic() + 2):
                waiting = pool.submit(background_probe)
                self.assertTrue(start.wait(1))
                self.assertTrue(admission.try_foreground())
                self.assertFalse(admission.try_foreground())
            try:
                with self.assertRaises(ModelFailure) as blocked:
                    with admission.background(monotonic() + 0.02):
                        self.fail("background admitted while foreground was active")
                self.assertEqual(blocked.exception.category, "timeout")
                self.assertFalse(waiting.done())
            finally:
                admission.finish_foreground()
            self.assertTrue(waiting.result(timeout=1))

    def test_close_wakes_background_waiter(self):
        admission = InferenceAdmission(2)
        self.assertTrue(admission.try_foreground())
        start = Event()

        def wait_for_permit():
            start.set()
            with admission.background(monotonic() + 5):
                self.fail("background admitted during shutdown")

        with ThreadPoolExecutor(max_workers=1) as pool:
            waiting = pool.submit(wait_for_permit)
            try:
                self.assertTrue(start.wait(1))
            finally:
                admission.close()
                admission.finish_foreground()
            with self.assertRaises(ModelFailure) as closed:
                waiting.result(timeout=1)
            self.assertEqual(closed.exception.category, "closed")
            self.assertFalse(admission.try_foreground())

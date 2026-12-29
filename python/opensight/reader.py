"""Single-owner capture reader with one bounded lookahead for local files."""

from concurrent.futures import ThreadPoolExecutor


class FileReader:
    def __init__(self, cap, *, width=0, prefetch=False):
        self.cap = cap
        self.width = width
        self.pool = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="decode") if prefetch else None
        )
        self.future = None
        self.done = False

    def _decode(self):
        import cv2

        ok, image = self.cap.read()
        if not ok:
            return None, None
        ts = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if self.width and image.shape[1] > self.width:
            image = cv2.resize(
                image, (self.width, round(image.shape[0] * self.width / image.shape[1]))
            )
        return ts, image

    def read(self):
        if self.done:
            return None, None
        if self.pool is None:
            result = self._decode()
        else:
            if self.future is None:
                self.future = self.pool.submit(self._decode)
            result = self.future.result()
            self.future = self.pool.submit(self._decode) if result[1] is not None else None
        self.done = result[1] is None
        return result

    def close(self):
        self.done = True
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None
        self.future = None

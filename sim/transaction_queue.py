import queue
import threading
from datetime import datetime, timezone


class TransactionQueue:
    """
    Thread-safe transaction queue.
    Wraps Python's queue.Queue for thread safety.
    Tracks push/pop counts and drop rate.
    """

    def __init__(self, maxsize: int = 500):
        self._queue = queue.Queue(maxsize=maxsize)
        self._lock = threading.Lock()
        self.total_pushed = 0
        self.total_popped = 0
        self.total_dropped = 0

    def push(self, chain: dict) -> bool:
        """Push a chain onto the queue. Drops if full."""
        try:
            self._queue.put_nowait(chain)
            with self._lock:
                self.total_pushed += 1
            return True
        except queue.Full:
            with self._lock:
                self.total_dropped += 1
            return False

    def pop(self, timeout: float = 0.1):
        """Pop a chain from the queue."""
        try:
            chain = self._queue.get(timeout=timeout)
            with self._lock:
                self.total_popped += 1
            return chain
        except queue.Empty:
            return None

    def size(self) -> int:
        """Current queue size."""
        return self._queue.qsize()

    def stats(self) -> dict:
        """Return queue statistics."""
        with self._lock:
            drop_rate = (
                self.total_dropped / self.total_pushed * 100
                if self.total_pushed > 0 else 0.0
            )
            return {
                "total_pushed": self.total_pushed,
                "total_popped": self.total_popped,
                "total_dropped": self.total_dropped,
                "drop_rate_pct": round(drop_rate, 2),
                "current_size": self.size()
            }
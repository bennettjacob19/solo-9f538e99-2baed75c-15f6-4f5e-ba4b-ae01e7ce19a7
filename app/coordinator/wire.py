"""采样线路闸门（协调端）。

前台（逐词续写）与后台（批量续写）共用同一组分片。闸门保证：

1. 两路采样合计**最多一笔分片请求在途**：任一通道发请求前先 acquire，
   拿到响应（或失败）后 release，其余通道在此期间只能等。
2. **前台插队**：后台在发每一笔分片请求前都先让前台。若当前有后台请求
   在途，前台最多等这一笔收尾；此后后台在前台这一步出词或报错前，
   一笔新请求都发不出去。

闸门只管“什么时候允许发分片请求”，不碰任何采样状态（词号/RNG/额度）。
另维护一份全局时间线，记录两路分片请求**实际发出的顺序**，供网页核对。
"""
from __future__ import annotations

import collections
import threading
import time


class Wire:
    def __init__(self, timeline_max=200):
        self._cv = threading.Condition()
        self._inflight = None  # (seq, chan, shard, op)
        self._fg_active = 0    # 正在执行的前台步数（含等待在途收尾）
        self._seq = 0
        self.timeline = collections.deque(maxlen=timeline_max)

    def begin_foreground(self):
        """前台一步开始：声明优先权。配对调用 end_foreground()。"""
        with self._cv:
            self._fg_active += 1
            self._cv.notify_all()

    def end_foreground(self):
        with self._cv:
            self._fg_active -= 1
            self._cv.notify_all()

    def acquire(self, chan, shard, op, stopped=None):
        """取得发一笔分片请求的许可，返回全局序号（实际发出顺序）。

        - fg：若已有一笔请求在途（只能是后台的），只等它收尾即可发送；
          等待期间持有优先权，后台不得再发下一笔。
        - bg：只要有前台活动（或在途请求未收尾），就一直等；并定期检查
          stopped 事件，支持网页手动停下后台。
        """
        with self._cv:
            while True:
                if stopped is not None and stopped.is_set():
                    raise StoppedError("后台已手动停止")
                if self._inflight is not None:
                    self._cv.wait(timeout=0.1)
                    continue
                if chan == "bg" and self._fg_active > 0:
                    self._cv.wait(timeout=0.1)
                    continue
                self._seq += 1
                seq = self._seq
                self._inflight = (seq, chan, shard, op)
                self.timeline.append({
                    "seq": seq, "chan": chan, "shard": shard, "op": op,
                    "sent": round(time.time(), 3), "done": None,
                })
                return seq

    def release(self, seq):
        with self._cv:
            if self._inflight is not None and self._inflight[0] == seq:
                self._inflight = None
            for ev in reversed(self.timeline):
                if ev["seq"] == seq:
                    ev["done"] = round(time.time(), 3)
                    break
            self._cv.notify_all()

    def wake(self):
        """唤醒等待者（手动停止时用）。"""
        with self._cv:
            self._cv.notify_all()

    def snapshot(self):
        with self._cv:
            inflight = None if self._inflight is None else {
                "seq": self._inflight[0], "chan": self._inflight[1],
                "shard": self._inflight[2], "op": self._inflight[3]}
            return {"inflight": inflight,
                    "fg_active": self._fg_active,
                    "next_seq": self._seq + 1,
                    "timeline": list(self.timeline)}


class StoppedError(Exception):
    """后台在等待线路时被手动停止。"""

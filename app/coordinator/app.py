"""协调端演练页（Flask）。

网页可填：至多 16 个提示词号、随机种子、top-p、单次尝试的通信额度；
逐词续写（前台）；另可启动一条**后台续写**，单独指定提示词号、种子、
top-p、单步额度和续写步数；可停/启任一分片、切换词表参数组、延迟下一
笔后台分片回包。

两路采样共用同一组分片，由 wire.Wire 保证：

- 两路合计**最多一笔分片请求在途**；
- 前台点续写后最多等当前在途的后台请求收尾，前台这一步出词或报错前，
  后台一笔新请求都发不出去（前台插队）；
- 后台被插队后接着完成原来那一步：已收到应答的分片请求不重发、已用
  字节接着计（meter 与分页视图都在同一次 distributed_step 调用内）。

两路各有独立会话（提示词/种子/top-p/额度/已确认词号/RNG），参数在后台
运行期间快照固定；后台遇到分片或额度错误即停下，保留已确认词号。
"""
import collections
import os
import threading
import time

import numpy as np
import requests
from flask import Flask, jsonify, render_template, request

from sampler import AttemptError, ShardClient, distributed_step
from wire import StoppedError, Wire

MAX_PROMPT = 16
MAX_BG_STEPS = 50
DEFAULT_VOCAB = 4096
WEIGHT_SETS = ["uniform", "head90"]


def create_app(shard_a_url=None, shard_b_url=None):
    app = Flask(__name__)
    app.json.compact = True
    clients = [
        ShardClient("A", shard_a_url
                    or os.environ.get("SHARD_A_URL", "http://127.0.0.1:5001")),
        ShardClient("B", shard_b_url
                    or os.environ.get("SHARD_B_URL", "http://127.0.0.1:5002")),
    ]

    lock = threading.Lock()        # 会话/后台状态
    fg_lock = threading.Lock()     # 前台一步内的分片请求序列串行化
    wire = Wire()
    session = {
        "prompt": [],
        "seed": 1234,
        "p": 0.9,
        "budget": 1024,
        "confirmed": [],
        "rng": np.random.default_rng(1234),
        "attempts": collections.deque(maxlen=100),
    }
    bg = {
        "status": "idle",          # idle | running | done | error | stopped
        "config": None,            # 运行开始时快照固定的参数组
        "confirmed": [],
        "rng": None,
        "attempts": collections.deque(maxlen=100),
        "thread": None,
        "stop": threading.Event(),
        "error": None,
        "started_at": None,
        "finished_at": None,
    }

    def reset_sequence():
        session["confirmed"] = []
        session["rng"] = np.random.default_rng(session["seed"])

    health_cache = {"at": 0.0, "data": None}
    HEALTH_TTL = 0.25  # 秒：网页每秒轮询，缓存避免健康检查本身占用分片连接

    def _shard_health_raw(client):
        try:
            r = requests.get(client.base_url + "/health", timeout=1.0)
            return r.json()
        except requests.RequestException as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def all_health(use_cache=True):
        if use_cache and health_cache["data"] is not None \
                and time.time() - health_cache["at"] < HEALTH_TTL:
            return [dict(h) for h in health_cache["data"]]
        data = []
        for c in clients:
            h = _shard_health_raw(c)
            h["name"] = c.name
            data.append(h)
        health_cache["at"] = time.time()
        health_cache["data"] = data
        return [dict(h) for h in data]

    def disarm_all_shards():
        """无条件解除两片上的延迟武装（后台手动停止/出错终止时用）。"""
        for c in clients:
            try:
                requests.post(f"{c.base_url}/admin/delay",
                              json={"ms": 0}, timeout=1.0)
            except requests.RequestException:
                pass

    def disarm_spent_shards():
        """解除已把延迟笔数消费完（delay_left==0）的分片武装。

        一次延迟武装同时发给两片，只有一片会在当前步命中；命中片归零后
        自动解除，另一片的未用武装在这里清掉，保证“延迟一笔”不会串到
        后续步骤。仍有剩余笔数的分片（count>1 的多笔武装）保持不动。
        """
        for c in clients:
            try:
                h = requests.get(c.base_url + "/health", timeout=1.0).json()
                if h.get("ok") and h.get("delay_left", 0) == 0 \
                        and h.get("delay_ms", 0) > 0:
                    requests.post(f"{c.base_url}/admin/delay",
                                  json={"ms": 0}, timeout=1.0)
            except requests.RequestException:
                pass

    def bg_view():
        return {
            "status": bg["status"],
            "running": bg["status"] == "running",
            "config": dict(bg["config"]) if bg["config"] else None,
            "confirmed": list(bg["confirmed"]),
            "attempts": list(bg["attempts"])[-30:],
            "error": bg["error"],
            "started_at": bg["started_at"],
            "finished_at": bg["finished_at"],
            "max_steps": MAX_BG_STEPS,
        }

    def state_view():
        healths = all_health()
        weight_set = None
        if all(h.get("ok") for h in healths) and len({h["set"] for h in healths}) == 1:
            weight_set = healths[0]["set"]
        return {
            "config": {
                "prompt": session["prompt"],
                "seed": session["seed"],
                "p": session["p"],
                "budget": session["budget"],
                "max_prompt": MAX_PROMPT,
                "weight_sets": WEIGHT_SETS,
            },
            "weight_set": weight_set,
            "confirmed": session["confirmed"],
            "attempts": list(session["attempts"])[-30:],
            "shards": [dict(h, name=c.name) for h, c in zip(healths, clients)],
            "bg": bg_view(),
            "wire": wire.snapshot(),
        }

    def validate_bg_params(body, healths):
        """校验后台启动参数（与前台会话互不影响）。"""
        raw = body.get("prompt", [])
        if isinstance(raw, str):
            raw = [t for t in raw.replace(",", " ").split() if t]
        if not isinstance(raw, list) or len(raw) > MAX_PROMPT:
            raise ValueError(f"提示词号至多 {MAX_PROMPT} 个")
        vocab = DEFAULT_VOCAB
        if all(h.get("ok") for h in healths):
            vocab = max(h["vocab"] for h in healths)
        prompt = []
        for t in raw:
            t = int(t)
            if not (0 <= t < vocab):
                raise ValueError(f"词号 {t} 超出词表 [0,{vocab})")
            prompt.append(t)
        seed = int(body.get("seed", 1234))
        if not (0 <= seed < 2 ** 63):
            raise ValueError("seed 超出范围")
        p = float(body.get("p", 0.9))
        if not (0.0 < p <= 1.0):
            raise ValueError("top-p 须在 (0,1] 内")
        budget = int(body.get("budget", 1024))
        if budget < 1:
            raise ValueError("通信额度必须为正整数")
        steps = int(body.get("steps", 5))
        if not (1 <= steps <= MAX_BG_STEPS):
            raise ValueError(f"续写步数须在 [1,{MAX_BG_STEPS}] 内")
        return {"prompt": prompt, "seed": seed, "p": p,
                "budget": budget, "steps": steps}

    def bg_worker():
        """后台续写线程：逐词采样，错误即停并保留已确认词号。"""
        cfg = bg["config"]
        rng = bg["rng"]
        try:
            while len(bg["confirmed"]) < cfg["steps"]:
                if bg["stop"].is_set():
                    with lock:
                        bg["status"] = "stopped"
                        bg["finished_at"] = round(time.time(), 3)
                    disarm_all_shards()
                    return
                index = len(bg["confirmed"])
                prefix = list(cfg["prompt"]) + list(bg["confirmed"])
                try:
                    token, meter = distributed_step(
                        clients, prefix, cfg["p"], cfg["budget"], rng,
                        chan="bg", wire=wire, stopped=bg["stop"])
                except StoppedError:
                    with lock:
                        bg["status"] = "stopped"
                        bg["finished_at"] = round(time.time(), 3)
                    disarm_all_shards()
                    return
                except AttemptError as exc:
                    rec = {"step": index, "ok": False, "cached": False,
                           "chan": "bg", "token": None,
                           "bytes": exc.meter.used, "budget": exc.meter.budget,
                           "messages": exc.meter.messages,
                           "error": {"kind": exc.kind, "detail": exc.detail}}
                    with lock:
                        bg["attempts"].append(rec)
                        bg["status"] = "error"
                        bg["error"] = rec["error"]
                        bg["finished_at"] = round(time.time(), 3)
                    disarm_all_shards()
                    return
                rec = {"step": index, "ok": True, "cached": False, "chan": "bg",
                       "token": token, "bytes": meter.used, "budget": meter.budget,
                       "messages": meter.messages, "error": None}
                with lock:
                    bg["confirmed"].append(token)
                    bg["attempts"].append(rec)
                # 本步内消费过的延迟笔，解除其余分片上未用的武装，
                # 保证一次“延迟”只影响当前/下一步，不串到后续步骤
                disarm_spent_shards()
            with lock:
                bg["status"] = "done"
                bg["finished_at"] = round(time.time(), 3)
        finally:
            disarm_spent_shards()
            with lock:
                bg["thread"] = None

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/state")
    def api_state():
        return jsonify(state_view())

    @app.post("/api/config")
    def api_config():
        body = request.get_json(force=True, silent=True) or {}
        with lock:
            try:
                new_prompt = session["prompt"]
                if "prompt" in body:
                    raw = body["prompt"]
                    if isinstance(raw, str):
                        raw = [t for t in raw.replace(",", " ").split() if t]
                    if not isinstance(raw, list) or len(raw) > MAX_PROMPT:
                        raise ValueError(f"提示词号至多 {MAX_PROMPT} 个")
                    vocab = DEFAULT_VOCAB
                    healths = all_health()
                    if all(h.get("ok") for h in healths):
                        vocab = max(h["vocab"] for h in healths)
                    new_prompt = []
                    for t in raw:
                        t = int(t)
                        if not (0 <= t < vocab):
                            raise ValueError(f"词号 {t} 超出词表 [0,{vocab})")
                        new_prompt.append(t)
                new_seed = int(body.get("seed", session["seed"]))
                if not (0 <= new_seed < 2 ** 63):
                    raise ValueError("seed 超出范围")
                new_p = float(body.get("p", session["p"]))
                if not (0.0 < new_p <= 1.0):
                    raise ValueError("top-p 须在 (0,1] 内")
                new_budget = int(body.get("budget", session["budget"]))
                if new_budget < 1:
                    raise ValueError("通信额度必须为正整数")
            except (TypeError, ValueError) as exc:
                return jsonify({"ok": False, "error": str(exc)}), 400
            # 提示词/种子/top-p 变化会重置已确认序列与抽样进度；只调额度不影响
            if (new_prompt != session["prompt"] or new_seed != session["seed"]
                    or new_p != session["p"]):
                session["prompt"] = new_prompt
                session["seed"] = new_seed
                session["p"] = new_p
                reset_sequence()
            session["budget"] = new_budget
            return jsonify({"ok": True, "state": state_view()})

    @app.post("/api/reset")
    def api_reset():
        with lock:
            reset_sequence()
            return jsonify({"ok": True, "state": state_view()})

    @app.post("/api/step")
    def api_step():
        body = request.get_json(force=True, silent=True) or {}
        with fg_lock:  # 前台并发点击也串行：同一时刻只有一个前台步在走线路
            with lock:
                n = len(session["confirmed"])
                try:
                    index = int(body.get("index", n))
                except (TypeError, ValueError):
                    return jsonify({"ok": False,
                                    "error": {"kind": "bad_index",
                                              "detail": "index 必须是整数"}}), 400
                if index < 0 or index > n:
                    return jsonify({"ok": False, "error": {
                        "kind": "bad_index",
                        "detail": f"只能逐步确认：当前已确认 {n} 步，请求第 {index} 步"}}), 409
                if index < n:  # 重发已确认的一步：返回原词号，零通信、不上线路
                    token = session["confirmed"][index]
                    rec = {"step": index, "ok": True, "cached": True,
                           "chan": "fg", "token": token,
                           "bytes": 0, "budget": session["budget"],
                           "messages": [], "error": None}
                    session["attempts"].append(rec)
                    return jsonify({"ok": True, "cached": True,
                                    "token": token, "attempt": rec})
                prefix = session["prompt"] + session["confirmed"]
                p, budget, rng = session["p"], session["budget"], session["rng"]

            # 声明前台优先权：后台下一笔分片请求会被挡到本步结束之后
            wire.begin_foreground()
            try:
                try:
                    token, meter = distributed_step(
                        clients, prefix, p, budget, rng,
                        chan="fg", wire=wire)
                except AttemptError as exc:
                    rec = {"step": index, "ok": False, "cached": False,
                           "chan": "fg", "token": None,
                           "bytes": exc.meter.used, "budget": exc.meter.budget,
                           "messages": exc.meter.messages,
                           "error": {"kind": exc.kind, "detail": exc.detail}}
                    with lock:
                        session["attempts"].append(rec)
                    return jsonify({"ok": False, "attempt": rec})
            finally:
                wire.end_foreground()
            rec = {"step": index, "ok": True, "cached": False, "chan": "fg",
                   "token": token, "bytes": meter.used, "budget": meter.budget,
                   "messages": meter.messages, "error": None}
            with lock:
                session["confirmed"].append(token)
                session["attempts"].append(rec)
            return jsonify({"ok": True, "cached": False,
                            "token": token, "attempt": rec})

    # ---------- 后台续写 ----------

    @app.post("/api/bg/start")
    def api_bg_start():
        body = request.get_json(force=True, silent=True) or {}
        with lock:
            if bg["status"] == "running":
                return jsonify({"ok": False,
                                "error": "后台续写正在运行，请先停止或等其结束"}), 409
            healths = all_health()
            try:
                cfg = validate_bg_params(body, healths)
            except (TypeError, ValueError) as exc:
                return jsonify({"ok": False, "error": str(exc)}), 400
            # 参数快照固定：运行期间前台改配置/额度都不影响后台
            bg["config"] = cfg
            bg["confirmed"] = []
            bg["rng"] = np.random.default_rng(cfg["seed"])
            bg["attempts"] = collections.deque(maxlen=100)
            bg["error"] = None
            bg["stop"].clear()
            bg["status"] = "running"
            bg["started_at"] = round(time.time(), 3)
            bg["finished_at"] = None
            t = threading.Thread(target=bg_worker, name="bg-worker", daemon=True)
            bg["thread"] = t
        t.start()
        return jsonify({"ok": True, "state": state_view()})

    @app.post("/api/bg/stop")
    def api_bg_stop():
        with lock:
            if bg["status"] != "running":
                return jsonify({"ok": False, "error": "后台当前未在运行"}), 409
            bg["stop"].set()
        wire.wake()  # 唤醒可能正在线路上等待的后台请求
        return jsonify({"ok": True, "state": state_view()})

    @app.post("/api/bg/delay")
    def api_bg_delay():
        """让下一笔后台分片请求的回包延迟 ms 毫秒（两片各武装 count 笔）。"""
        body = request.get_json(force=True, silent=True) or {}
        try:
            ms = int(body.get("ms", 0))
            count = int(body.get("count", 1))
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "ms/count 必须是整数"}), 400
        if not (0 <= ms <= 60000) or not (1 <= count <= 100):
            return jsonify({"ok": False,
                            "error": "ms 须在 [0,60000]、count 在 [1,100]"}), 400
        results = []
        for c in clients:
            try:
                r = requests.post(f"{c.base_url}/admin/delay",
                                  json={"ms": ms, "chan": "bg", "count": count},
                                  timeout=2.0)
                results.append({"shard": c.name, "status": r.status_code,
                                "body": r.json()})
            except requests.RequestException as exc:
                results.append({"shard": c.name, "error": str(exc)})
        ok = all(r.get("status") == 200 for r in results)
        return jsonify({"ok": ok, "results": results,
                        "state": state_view() if ok else None}), \
            (200 if ok else 502)

    # ---------- 分片管理 ----------

    @app.post("/api/shard/<name>/<action>")
    def api_shard(name, action):
        if action not in ("suspend", "resume"):
            return jsonify({"ok": False, "error": "未知操作"}), 400
        client = next((c for c in clients if c.name == name.upper()), None)
        if client is None:
            return jsonify({"ok": False, "error": "未知分片"}), 404
        try:
            r = requests.post(f"{client.base_url}/admin/{action}", timeout=2.0)
            return jsonify({"ok": r.status_code == 200, "shard": r.json()})
        except requests.RequestException as exc:
            return jsonify({"ok": False, "error": str(exc)}), 502

    @app.post("/api/weightset")
    def api_weightset():
        body = request.get_json(force=True, silent=True) or {}
        name = str(body.get("set", ""))
        if name not in WEIGHT_SETS:
            return jsonify({"ok": False,
                            "error": f"未知参数组 {name!r}，可选 {WEIGHT_SETS}"}), 400
        with lock:
            if bg["status"] == "running":
                return jsonify({"ok": False,
                                "error": "后台续写运行期间参数组固定，不能切换"}), 409
        results = []
        for c in clients:
            try:
                r = requests.post(f"{c.base_url}/admin/load",
                                  json={"set": name}, timeout=3.0)
                results.append({"shard": c.name, "status": r.status_code,
                                "body": r.json()})
            except requests.RequestException as exc:
                results.append({"shard": c.name, "error": str(exc)})
        if all(r.get("status") == 200 for r in results):
            with lock:
                reset_sequence()  # 换参数组后已确认序列不再可比，重新开始
            health_cache["data"] = None  # 强制下次重新拉取健康状态
            return jsonify({"ok": True, "results": results, "state": state_view()})
        return jsonify({"ok": False, "results": results}), 502

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), threaded=True)

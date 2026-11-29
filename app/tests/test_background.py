"""后台续写 + 前台插队验收测试。

覆盖：
- 后台独立参数：与同种子整表参照逐词一致，与前台互不影响；
- 两路合计最多一笔分片请求在途（时间线区间不重叠）；
- 前台插队：延迟的后台请求在途时，前台最多等它收尾，随后整条前台步
  插在后台两步之间；后台续跑时已应答分片不重发、字节接着计；
- 前台失败（分片挂起）后后台继续完成；
- 后台遇分片/额度错误即停，保留已确认词号；提额后续跑序列不变；
- 后台运行期间参数组锁定；手动停止；启动参数校验。
"""
import time

import requests

from conftest import (configure, coord_app_mod, load_param_dicts, step,
                      shard_app_mod)
from reference import reference_sequence

PROMPT = [3, 1, 4, 1, 5, 9, 2, 6]
SEED = 42
BG_PROMPT = [10, 20, 30]
BG_SEED = 2026


def wait_status(client, target, timeout=30.0):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = client.get("/api/state").get_json()["bg"]["status"]
        if last == target:
            return last
        if target != "running" and last in ("error", "done", "stopped"):
            return last
        time.sleep(0.05)
    raise AssertionError(f"等待后台状态 {target} 超时，当前 {last}")


def bg_start(client, **kw):
    body = dict(prompt=BG_PROMPT, seed=BG_SEED, p=0.9, budget=4096, steps=4)
    body.update(kw)
    r = client.post("/api/bg/start", json=body)
    assert r.status_code == 200, r.get_json()
    assert r.get_json()["ok"], r.get_json()


def bg_state(client):
    return client.get("/api/state").get_json()["bg"]


def timeline(client):
    return client.get("/api/state").get_json()["wire"]["timeline"]


def assert_single_inflight(client):
    """全局不变量：任意两笔分片请求的在途区间不重叠。"""
    evs = sorted(timeline(client), key=lambda e: e["seq"])
    for prev, cur in zip(evs, evs[1:]):
        assert prev["done"] is not None and cur["done"] is not None
        assert cur["sent"] >= prev["done"], (prev, cur)
    assert [e["seq"] for e in evs] == list(range(1, len(evs) + 1))


def bg_seqs(client):
    return [m["seq"] for a in bg_state(client)["attempts"] for m in a["messages"]]


def test_background_matches_standalone_reference(shard_urls):
    url_a, url_b = shard_urls("uniform")
    client = coord_app_mod.create_app(url_a, url_b).test_client()
    bg_start(client, steps=8, budget=1 << 20)
    wait_status(client, "done")
    bg = bg_state(client)
    exp = reference_sequence(load_param_dicts("uniform"), BG_PROMPT, BG_SEED, 0.9, 8)
    assert bg["confirmed"] == exp
    assert bg["error"] is None
    assert_single_inflight(client)


def test_two_channels_independent_sequences(shard_urls):
    url_a, url_b = shard_urls("uniform")
    client = coord_app_mod.create_app(url_a, url_b).test_client()
    configure(client, prompt=PROMPT, seed=SEED, p=0.9, budget=1 << 20)
    bg_start(client, steps=6, budget=1 << 20)
    wait_status(client, "done")
    # 前台再单独跑：各自与单独运行（整表参照）一致
    fg = [step(client)["token"] for _ in range(5)]
    fg_exp = reference_sequence(load_param_dicts("uniform"), PROMPT, SEED, 0.9, 5)
    bg_exp = reference_sequence(load_param_dicts("uniform"), BG_PROMPT, BG_SEED, 0.9, 6)
    assert fg == fg_exp
    assert bg_state(client)["confirmed"] == bg_exp
    assert_single_inflight(client)
    # 通道标记正确
    chans = {e["chan"] for e in timeline(client)}
    assert chans == {"fg", "bg"}


def test_foreground_queue_jumps_and_bg_resumes_without_resend(shard_urls):
    url_a, url_b = shard_urls("uniform")
    client = coord_app_mod.create_app(url_a, url_b).test_client()
    configure(client, prompt=PROMPT, seed=SEED, p=0.9, budget=4096)
    # 先武装延迟再启动：后台第一笔命中的分片请求必被延迟（两片各 1 笔）
    r = client.post("/api/bg/delay", json={"ms": 1200, "count": 1})
    assert r.get_json()["ok"], r.get_json()
    bg_start(client, steps=4, budget=4096)

    # 捕获被延迟（在途超过 0.3s）的那笔后台请求
    deadline = time.time() + 10
    infl = None
    while time.time() < deadline:
        snap = client.get("/api/state").get_json()["wire"]
        if snap["inflight"] and snap["inflight"]["chan"] == "bg":
            ev = next((e for e in snap["timeline"]
                       if e["seq"] == snap["inflight"]["seq"]), None)
            if ev and time.time() - ev["sent"] > 0.3:
                infl = snap["inflight"]
                break
        time.sleep(0.02)
    assert infl is not None, "未捕获到被延迟的后台请求"

    t0 = time.time()
    fr = step(client)  # 前台插队
    waited = time.time() - t0
    assert fr["ok"], fr
    # 前台最多等当前在途后台请求收尾：有可观等待（在等那笔延迟请求），
    # 但远短于“再等一整步延迟”的时间
    assert 0.15 < waited < 3.0, waited

    wait_status(client, "done")
    bg = bg_state(client)
    assert bg["status"] == "done" and len(bg["confirmed"]) == 4
    assert bg["error"] is None

    evs = sorted(timeline(client), key=lambda e: e["seq"])
    delayed = next(e for e in evs if e["seq"] == infl["seq"])
    assert delayed["chan"] == "bg"
    fg_evs = [e for e in evs if e["chan"] == "fg"]
    bg_evs = [e for e in evs if e["chan"] == "bg"]
    # 整条前台步（其全部请求）夹在延迟那笔 bg 与后续 bg 请求之间
    assert fg_evs[0]["seq"] == delayed["seq"] + 1
    assert all(e["seq"] > delayed["seq"] for e in fg_evs)
    assert bg_evs[-1]["seq"] > fg_evs[-1]["seq"]
    # 延迟期间没有第二笔 bg 请求在途：延迟笔之前的后台请求都已收尾，
    # 之后的后台请求都排在整条前台步之后
    assert delayed in bg_evs
    for e in bg_evs:
        if e["seq"] < delayed["seq"]:
            assert e["done"] <= delayed["sent"]
    next_bg = next(e for e in bg_evs if e["seq"] > delayed["seq"])
    assert next_bg["sent"] >= fg_evs[-1]["done"]
    # 后台分片请求无重发：序号唯一递增，且都能在时间线的 bg 事件中对上
    seqs = bg_seqs(client)
    assert len(seqs) == len(set(seqs))
    assert seqs == sorted(seqs)
    assert set(seqs) == {e["seq"] for e in bg_evs}
    # 后台序列仍与单独运行一致
    exp = reference_sequence(load_param_dicts("uniform"), BG_PROMPT, BG_SEED, 0.9, 4)
    assert bg["confirmed"] == exp
    assert_single_inflight(client)


def test_foreground_failure_then_background_continues(shard_urls):
    url_a, url_b = shard_urls("uniform")
    client = coord_app_mod.create_app(url_a, url_b).test_client()
    configure(client, prompt=PROMPT, seed=SEED, p=0.9, budget=4096)
    # 先单独跑一步前台，量出完整一步的字节数，再把额度压到差 1 字节：
    # 前台必在一步中途因额度失败（且至少发过一笔分片请求），不改动分片状态，
    # 因而后台不受任何影响，确定性地验证“前台失败后后台继续”。
    ok = step(client)
    assert ok["ok"]
    full_bytes = ok["attempt"]["bytes"]
    client.post("/api/reset")
    configure(client, prompt=PROMPT, seed=SEED, p=0.9, budget=full_bytes - 1)

    # 只延迟分片 A：后台每步第一笔就是 A:top，保证捕获到在途的后台请求
    ra = requests.post(f"{url_a}/admin/delay",
                       json={"ms": 1000, "chan": "bg", "count": 5}, timeout=2.0)
    assert ra.status_code == 200
    bg_start(client, steps=4, budget=4096)

    deadline = time.time() + 10
    infl = None
    while time.time() < deadline:
        snap = client.get("/api/state").get_json()["wire"]
        if snap["inflight"] and snap["inflight"]["chan"] == "bg":
            ev = next((e for e in snap["timeline"]
                       if e["seq"] == snap["inflight"]["seq"]), None)
            if ev and time.time() - ev["sent"] > 0.2:
                infl = snap["inflight"]
                break
        time.sleep(0.02)
    assert infl is not None and infl["shard"] == "A"

    t0 = time.time()
    fr = step(client)  # 前台先等在途后台请求收尾，再因额度不足失败
    waited = time.time() - t0
    assert not fr["ok"]
    assert fr["attempt"]["error"]["kind"] == "budget_exceeded"
    assert fr["attempt"]["bytes"] <= full_bytes - 1  # 失败也不超额
    assert waited > 0.15  # 确实等了在途的后台请求，而非立即失败

    # 分片状态未被改动，后台照常续完，序列与单独运行一致
    wait_status(client, "done")
    bg = bg_state(client)
    assert bg["status"] == "done" and bg["error"] is None
    exp = reference_sequence(load_param_dicts("uniform"), BG_PROMPT, BG_SEED, 0.9, 4)
    assert bg["confirmed"] == exp
    # 前台失败没有产生确认词；后台请求序号无重发
    assert client.get("/api/state").get_json()["confirmed"] == []
    seqs = bg_seqs(client)
    assert len(seqs) == len(set(seqs))
    assert_single_inflight(client)


def test_bg_bytes_and_messages_identical_with_and_without_jump(shard_urls):
    """同一后台参数跑两遍：被前台插过队的一遍，每步字节/消息数与
    无插队的单独运行完全一致（已应答分片不重发、已用字节接着计）。"""
    def run_once(client, jump):
        if jump:
            client.post("/api/bg/delay", json={"ms": 600, "count": 1})
        bg_start(client, steps=4, budget=4096)
        if jump:
            deadline = time.time() + 10
            while time.time() < deadline:
                snap = client.get("/api/state").get_json()["wire"]
                if snap["inflight"] and snap["inflight"]["chan"] == "bg":
                    ev = next((e for e in snap["timeline"]
                               if e["seq"] == snap["inflight"]["seq"]), None)
                    if ev and time.time() - ev["sent"] > 0.2:
                        break
                time.sleep(0.02)
            assert step(client)["ok"]  # 前台插队一步
        wait_status(client, "done")
        return [(a["step"], a["bytes"], len(a["messages"]),
                 [(m["shard"], m["op"], m["req"], m["resp"]) for m in a["messages"]])
                for a in bg_state(client)["attempts"] if a["ok"]]

    url_a, url_b = shard_urls("uniform")
    plain = run_once(coord_app_mod.create_app(url_a, url_b).test_client(), False)
    jumped = run_once(coord_app_mod.create_app(url_a, url_b).test_client(), True)
    assert plain == jumped  # 每步字节数、消息笔数与每条消息的收发字节完全相同


def test_background_error_stops_and_keeps_confirmed_tokens(shard_urls):
    url_a, url_b = shard_urls("uniform")
    client = coord_app_mod.create_app(url_a, url_b).test_client()
    # 额度小到一步都走不完（首页两个 top 请求体都发不出去）
    bg_start(client, steps=5, budget=8)
    wait_status(client, "error")
    bg = bg_state(client)
    assert bg["status"] == "error"
    assert bg["error"]["kind"] == "budget_exceeded"
    assert bg["confirmed"] == []  # 失败不确认词号，已确认部分保留（此处为 0）
    assert bg["attempts"][-1]["bytes"] <= 8  # 失败也不超额
    # 提额后用同参数重新启动：序列与单独运行一致
    bg_start(client, steps=5, budget=4096)
    wait_status(client, "done")
    exp = reference_sequence(load_param_dicts("uniform"), BG_PROMPT, BG_SEED, 0.9, 5)
    assert bg_state(client)["confirmed"] == exp
    assert_single_inflight(client)


def test_background_shard_failure_keeps_partial_tokens(shard_urls):
    url_a, url_b = shard_urls("uniform")
    client = coord_app_mod.create_app(url_a, url_b).test_client()
    # 分片 A 长延迟：挂 B 时后台必然正卡在 A 的在途请求上，撞 B 的只能是
    # 后台后续步骤，避免“挂起时后台恰好已跑完”的竞态
    ra = requests.post(f"{url_a}/admin/delay",
                       json={"ms": 800, "chan": "bg", "count": 50}, timeout=2.0)
    assert ra.status_code == 200
    bg_start(client, steps=6, budget=4096)
    # 等后台确认 2 个词后，趁下一笔 A 请求在途挂掉分片 B
    deadline = time.time() + 15
    while time.time() < deadline and len(bg_state(client)["confirmed"]) < 2:
        time.sleep(0.05)
    deadline = time.time() + 10
    while time.time() < deadline:
        snap = client.get("/api/state").get_json()["wire"]
        if snap["inflight"] and snap["inflight"]["chan"] == "bg":
            break
        time.sleep(0.02)
    client.post("/api/shard/B/suspend")
    wait_status(client, "error")
    bg = bg_state(client)
    assert bg["error"]["kind"] == "shard_unavailable"
    kept = list(bg["confirmed"])
    assert len(kept) >= 2
    # 恢复后用同参数重启：前 len(kept) 个词与保留词号一致（同种子同前缀）
    client.post("/api/shard/B/resume")
    requests.post(f"{url_a}/admin/delay", json={"ms": 0}, timeout=2.0)
    bg_start(client, steps=6, budget=4096)
    wait_status(client, "done")
    exp = reference_sequence(load_param_dicts("uniform"), BG_PROMPT, BG_SEED, 0.9, 6)
    assert bg_state(client)["confirmed"][:len(kept)] == kept
    assert bg_state(client)["confirmed"] == exp
    assert_single_inflight(client)


def test_weightset_locked_while_background_running(shard_urls):
    url_a, url_b = shard_urls("uniform")
    client = coord_app_mod.create_app(url_a, url_b).test_client()
    client.post("/api/bg/delay", json={"ms": 800, "count": 1})
    bg_start(client, steps=3, budget=4096)
    r = client.post("/api/weightset", json={"set": "head90"})
    assert r.status_code == 409
    wait_status(client, "done")
    # 结束后可以切换
    r = client.post("/api/weightset", json={"set": "head90"})
    assert r.get_json()["ok"]
    assert client.get("/api/state").get_json()["weight_set"] == "head90"


def test_background_manual_stop(shard_urls):
    url_a, url_b = shard_urls("uniform")
    client = coord_app_mod.create_app(url_a, url_b).test_client()
    client.post("/api/bg/delay", json={"ms": 1000, "count": 5})
    bg_start(client, steps=10, budget=4096)
    time.sleep(0.3)
    r = client.post("/api/bg/stop")
    assert r.get_json()["ok"]
    wait_status(client, "stopped")
    bg = bg_state(client)
    assert bg["status"] == "stopped"
    kept = list(bg["confirmed"])
    # 停止后没有新的在途请求，且延迟武装被清理（强制绕过健康缓存确认真实状态）
    assert client.get("/api/state").get_json()["wire"]["inflight"] is None
    time.sleep(0.3)
    for h in client.get("/api/state").get_json()["shards"]:
        assert h["delay_ms"] == 0
    # 再启动一条新的后台续写正常
    bg_start(client, steps=3, budget=4096)
    wait_status(client, "done")
    assert len(bg_state(client)["confirmed"]) == 3
    assert_single_inflight(client)


def test_background_start_validation(shard_urls):
    url_a, url_b = shard_urls("uniform")
    client = coord_app_mod.create_app(url_a, url_b).test_client()
    base = dict(prompt=BG_PROMPT, seed=BG_SEED, p=0.9, budget=4096, steps=4)
    bad = [
        {"prompt": [99999]},                       # 词号越界
        {"seed": -1},                              # seed 越界
        {"p": 0},                                  # top-p 越界
        {"budget": 0},                             # 额度非正
        {"steps": 0}, {"steps": 51},               # 步数越界
        {"prompt": list(range(17))},               # 提示词超长
    ]
    for body in bad:
        r = client.post("/api/bg/start", json={**base, **body})
        assert r.status_code == 400, (body, r.get_json())
    # 运行中重复启动被拒
    bg_start(client, steps=2)
    r = client.post("/api/bg/start", json={"steps": 2})
    assert r.status_code == 409
    wait_status(client, "done")
    # 未运行时停止报错
    r = client.post("/api/bg/stop")
    assert r.status_code == 409

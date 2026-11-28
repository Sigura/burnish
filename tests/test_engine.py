import json
from dataclasses import replace

import httpx
import pytest

from burnish.config import LocalServerConfig
from burnish.engine import EngineError, LlamaEngine, Reply, ServerEngine, no_think_formatter
from burnish.models import ModelStore
from burnish.selector import Selection


class FakeLlama:
    def __init__(self, reply="She goes home.", finish_reason="stop", error=None):
        self.reply = reply
        self.finish_reason = finish_reason
        self.error = error
        self.calls = []
        self.closed = False

    def create_chat_completion(self, **kwargs):
        if self.error:
            raise self.error
        self.calls.append(kwargs)
        return {"choices": [{"message": {"content": self.reply}, "finish_reason": self.finish_reason}]}

    def close(self):
        self.closed = True


class FakeTimer:
    def __init__(self, seconds, callback):
        self.seconds = seconds
        self.callback = callback
        self.started = False
        self.cancelled = False

    def start(self):
        self.started = True

    def cancel(self):
        self.cancelled = True


@pytest.fixture
def setup(cfg, tmp_path):
    custom = replace(cfg, engine=replace(cfg.engine, models_dir=tmp_path))
    for name, directory in (("gemma3:4b", "gemma3-4b"), ("qwen3:14b", "qwen3-14b")):
        (tmp_path / directory).mkdir()
        (tmp_path / directory / "m-Q4_K_M.gguf").write_bytes(b"x")

    class Setup:
        llamas = []
        loads = []
        timers = []
        next_llama = None

    def factory(**kwargs):
        Setup.loads.append(kwargs)
        llama = Setup.next_llama or FakeLlama()
        Setup.llamas.append(llama)
        return llama

    def timer(seconds, callback):
        created = FakeTimer(seconds, callback)
        Setup.timers.append(created)
        return created

    def gpu_free(gpu):
        Setup.free_queries.append(gpu)
        return Setup.free.pop(0) if Setup.free else None

    Setup.engine = LlamaEngine(custom.engine, ModelStore(custom), factory, timer, gpu_free)
    Setup.llamas, Setup.loads, Setup.timers, Setup.free, Setup.free_queries = [], [], [], [], []
    return Setup


GEMMA = Selection("gemma3:4b", 60, True, options={"n_gpu_layers": -1})
GEMMA_CPU = Selection("gemma3:4b", 600, False, options={"n_gpu_layers": 0})
QWEN = Selection("qwen3:14b", 60, True, options={"n_gpu_layers": -1})
GEMMA_GPU1 = Selection("gemma3:4b", 60, True, options={"n_gpu_layers": -1, "main_gpu": 1, "split_mode": 0}, gpu=1)


def test_chat_is_deterministic_and_passes_model_options(setup):
    reply = setup.engine.chat(GEMMA, "sys", "usr", 100)
    assert reply.text == "She goes home."
    assert reply.truncated is False
    load = setup.loads[0]
    assert load["n_gpu_layers"] == -1
    assert load["seed"] == 0
    assert load["model_path"].endswith("m-Q4_K_M.gguf")
    call = setup.llamas[0].calls[0]
    assert call["temperature"] == 0
    assert call["max_tokens"] == 100
    assert call["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]


def test_thinking_disabled_only_for_qwen3(setup):
    setup.engine.chat(QWEN, "sys", "usr", 100)
    assert setup.llamas[-1].calls[0]["messages"][1]["content"] == "usr /no_think"
    setup.engine.chat(GEMMA, "sys", "usr", 100)
    assert setup.llamas[-1].calls[0]["messages"][1]["content"] == "usr"


class TemplateLlama:
    def __init__(self, template):
        self.metadata = {"tokenizer.chat_template": template}

    def token_eos(self):
        return 2

    def token_bos(self):
        return -1

    def detokenize(self, tokens, special=False):
        return b"<eos>"


QWEN38_TEMPLATE = (
    "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}<|assistant|>"
    "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n"
    "{% else %}<think>\n{% endif %}"
)


def test_template_thinking_is_turned_off():
    formatter = no_think_formatter(TemplateLlama(QWEN38_TEMPLATE))
    prompt = formatter(messages=[{"role": "user", "content": "hi"}]).prompt
    assert prompt == "<|user|>hi<|assistant|><think>\n\n</think>\n\n"


def test_templates_without_the_switch_keep_the_default_handler():
    assert no_think_formatter(TemplateLlama("{% for m in messages %}{{ m.content }}{% endfor %}")) is None


def test_length_finish_is_reported_as_truncated(setup):
    setup.next_llama = FakeLlama(finish_reason="length")
    assert setup.engine.chat(GEMMA, "s", "u", 10).truncated is True


def test_model_stays_loaded_between_requests(setup):
    setup.engine.chat(GEMMA, "s", "u", 10)
    setup.engine.chat(GEMMA, "s", "u", 10)
    assert len(setup.loads) == 1
    assert setup.timers[0].cancelled is True


def test_switching_model_or_device_closes_the_previous_one(setup):
    setup.engine.chat(GEMMA, "s", "u", 10)
    first = setup.llamas[0]
    setup.engine.chat(GEMMA_CPU, "s", "u", 10)
    assert first.closed is True
    assert setup.loads[1]["n_gpu_layers"] == 0


def test_idle_timer_unloads_after_keep_alive(setup):
    setup.engine.chat(GEMMA, "s", "u", 10)
    timer = setup.timers[-1]
    assert timer.seconds == 60 and timer.started
    timer.callback()
    assert setup.llamas[0].closed is True
    setup.engine.chat(GEMMA, "s", "u", 10)
    assert len(setup.loads) == 2


def test_missing_weights_name_the_pull_command(setup):
    missing = Selection("phi4-mini", 60, True)
    with pytest.raises(EngineError, match="burnish-models pull phi4-mini"):
        setup.engine.chat(missing, "s", "u", 10)


def test_unknown_model_is_an_engine_error(setup):
    with pytest.raises(EngineError, match="Unknown model"):
        setup.engine.chat(Selection("nope", 60, True), "s", "u", 10)


def test_load_failure_is_an_engine_error(cfg, tmp_path):
    custom = replace(cfg, engine=replace(cfg.engine, models_dir=tmp_path))
    (tmp_path / "gemma3-4b").mkdir()
    (tmp_path / "gemma3-4b" / "m-Q4_K_M.gguf").write_bytes(b"x")

    def factory(**kwargs):
        raise ValueError("Failed to load model")

    engine = LlamaEngine(custom.engine, ModelStore(custom), factory, FakeTimer)
    with pytest.raises(EngineError, match="Could not load"):
        engine.chat(GEMMA, "s", "u", 10)


def test_inference_failure_is_an_engine_error_and_still_arms_the_timer(setup):
    setup.next_llama = FakeLlama(error=ValueError("context window"))
    with pytest.raises(EngineError, match="Inference"):
        setup.engine.chat(GEMMA, "s", "u", 10)
    assert setup.timers[-1].started


def test_own_vram_is_the_drop_in_free_memory_on_its_gpu(setup):
    setup.free = [20000, 15000]
    setup.engine.chat(GEMMA_GPU1, "s", "u", 10)
    assert setup.free_queries == [1, 1]
    assert setup.loads[0]["main_gpu"] == 1 and setup.loads[0]["split_mode"] == 0
    assert setup.engine.vram_mb(1) == 5000
    assert setup.engine.vram_mb(0) == 0
    setup.engine.unload()
    assert setup.engine.vram_mb(1) == 0


def test_cpu_load_does_not_query_gpus(setup):
    setup.engine.chat(GEMMA_CPU, "s", "u", 10)
    assert setup.free_queries == []


def test_moving_to_another_gpu_reloads(setup):
    setup.free = [20000, 15000, 20000, 15000]
    setup.engine.chat(GEMMA_GPU1, "s", "u", 10)
    moved = replace(GEMMA_GPU1, gpu=2, options={**GEMMA_GPU1.options, "main_gpu": 2})
    setup.engine.chat(moved, "s", "u", 10)
    assert len(setup.loads) == 2
    assert setup.llamas[0].closed is True
    assert setup.engine.vram_mb(2) == 5000 and setup.engine.vram_mb(1) == 0


class FakeServer:
    def __init__(self):
        self.requests = []
        self.reply = {"choices": [{"message": {"content": "Fixed."}, "finish_reason": "stop"}]}
        self.status = 200
        self.down = False

    def __call__(self, request):
        if self.down:
            raise httpx.ConnectError("down")
        self.requests.append(json.loads(request.content))
        return httpx.Response(self.status, json=self.reply)


def server_engine(fake):
    cfg = LocalServerConfig("http://127.0.0.1:8091", "qwen3.6-35b-a3b", 5)
    return ServerEngine(cfg, transport=httpx.MockTransport(fake))


def test_server_engine_sends_a_no_thinking_chat_to_the_selected_model():
    fake = FakeServer()
    reply = server_engine(fake).chat(Selection("qwen3.6-35b-a3b", 0, True), "sys", "user", 100)
    assert reply == Reply("Fixed.", False)
    body = fake.requests[0]
    assert body["model"] == "qwen3.6-35b-a3b"
    assert body["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "user"}]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert (body["temperature"], body["max_tokens"]) == (0, 100)


def test_server_engine_reports_truncation():
    fake = FakeServer()
    fake.reply = {"choices": [{"message": {"content": "Cut"}, "finish_reason": "length"}]}
    assert server_engine(fake).chat(Selection("m", 0, True), "s", "u", 10).truncated


@pytest.mark.parametrize("problem", ["down", "status", "garbage"])
def test_server_engine_failures_are_engine_errors(problem):
    fake = FakeServer()
    fake.down = problem == "down"
    fake.status = 500 if problem == "status" else 200
    if problem == "garbage":
        fake.reply = {"unexpected": True}
    with pytest.raises(EngineError):
        server_engine(fake).chat(Selection("m", 0, True), "s", "u", 10)

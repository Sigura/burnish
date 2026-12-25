import argparse
import fnmatch
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
import tomllib
import urllib.error
import urllib.request
from datetime import datetime
from functools import cache
from pathlib import Path

ROOT = Path(__file__).parent
SYSTEM = (
    "You are an expert software engineer. Reply with the complete contents of the requested file in a single "
    "fenced code block. Do not omit any part of the file."
)
RUNNERS = {
    "python": (["python3", "-s", "-E", "test.py"], "_runner.py", "python3"),
    "bash": (["bash", "test.sh"], "assert.sh", "bash"),
    "kotlin": (["bash", "test.sh"], "TestKit.kt", "kotlinc"),
    "javascript": (["node", "test.js"], "testkit.js", "node"),
    "c": (["bash", "test.sh"], "testkit.h", "gcc"),
    "cpp": (["bash", "test.sh"], "testkit.h", "g++"),
    "glsl": (["python3", "-s", "-E", "test.py"], "glslkit.py", "python3"),
}
SAMPLING = ("top_p", "top_k", "min_p", "presence_penalty", "repeat_penalty")
TEST_TIMEOUT = 60
FEEDBACK_CHARS = 3000
FEEDBACK_FLOOR = 1000  # test output kept when the regressed-tests note takes space
REGRESSED_NAMES = 10


def load_tasks(task_dir: Path, pattern: str, langs: set[str]) -> list[dict]:
    tasks = []
    for path in sorted(task_dir.glob(f"{pattern}/task.toml")):
        task = tomllib.loads(path.read_text())
        task["id"] = path.parent.name
        task["dir"] = path.parent
        if task["lang"] in langs:
            tasks.append(task)
    return tasks


def extract_code(reply: str) -> str | None:
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.S)
    blocks = re.findall(r"```[^\n]*\n(.*?)```", reply, flags=re.S)
    return blocks[-1] if blocks else None


def run_test_cmd(cmd: list[str], work: Path, timeout: int = TEST_TIMEOUT, env: dict | None = None) -> subprocess.CompletedProcess:
    """subprocess.run with the tests in their own process group, killed as a whole afterwards: a timeout alone kills
    only the test runner, and a solution it started kept running (one awk grew to 82 GB)."""
    proc = subprocess.Popen(cmd, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True, env={**os.environ, **env} if env else None)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        raise
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def parse_report(text: str) -> tuple[list[tuple[str, bool, int]], int]:
    """CE_TEST_REPORT rows as (name, passed, line), and how many rows did not parse (cut off by a timeout kill)."""
    rows, skipped = [], 0
    for row in text.splitlines():
        # status first and line last; a tab inside the test name stays in the name
        status, _, rest = row.partition("\t")
        name, _, line = rest.rpartition("\t")
        if not name or not line.strip().isdigit():
            skipped += 1
            continue
        rows.append((name, status == "PASS", int(line)))
    return rows, skipped


def run_tests(task: dict, code: str, only: list[str] | None = None, report: list | None = None,
              skipped: list | None = None) -> tuple[bool, str]:
    """only: run just these test names (the helpers read CE_TESTS_ONLY). report: gets one (name, passed, line) per
    test that ran (CE_TEST_REPORT; line is the bash caller line, 0 elsewhere). skipped: gets the count of report rows
    that did not parse."""
    cmd, helper, _ = RUNNERS[task["lang"]]
    with tempfile.TemporaryDirectory(prefix=f"ce-{task['id']}-") as tmp, \
            tempfile.TemporaryDirectory(prefix="ce-ctl-") as ctl:
        work = Path(tmp)
        shutil.copy(ROOT / "lib" / helper, work / helper)
        for f in task["dir"].iterdir():
            if f.name.lower().startswith(("test", "fixture")):
                shutil.copy(f, work / f.name)
        (work / task["file"]).write_text(code)
        env = {}
        if only is not None:
            env["CE_TESTS_ONLY"] = str(Path(ctl) / "only.txt")
            Path(env["CE_TESTS_ONLY"]).write_text("".join(f"{n}\n" for n in only))
        if report is not None:
            env["CE_TEST_REPORT"] = str(Path(ctl) / "report.tsv")
        try:
            proc = run_test_cmd(cmd, work, env=env)
        except subprocess.TimeoutExpired:
            return False, f"tests timed out after {TEST_TIMEOUT} s"
        finally:
            if report is not None and Path(env["CE_TEST_REPORT"]).exists():
                rows, bad = parse_report(Path(env["CE_TEST_REPORT"]).read_text())
                report.extend(rows)
                if skipped is not None:
                    skipped.append(bad)
        output = (proc.stdout + proc.stderr).strip()
        return proc.returncode == 0, output


def chat(url: str, messages: list[dict], args, think: bool = False, logprobs: bool = False) -> dict:
    if args.repeat_prompt in ("first", "all"):
        users = [i for i, m in enumerate(messages) if m["role"] == "user"]
        twice = users[:1] if args.repeat_prompt == "first" else users
        messages = [{**m, "content": f"{m['content']}\n\n{m['content']}"} if i in twice else m
                    for i, m in enumerate(messages)]
    body = {"messages": messages, "temperature": args.temperature, "seed": args.seed, "max_tokens": args.max_tokens}
    if logprobs:
        body["logprobs"] = True
    for key in SAMPLING:
        if getattr(args, key) is not None:
            body[key] = getattr(args, key)
    if args.model:
        body["model"] = args.model
    if think:
        # DeepSeek on KT reads `thinking`, Qwen on llama.cpp `enable_thinking`
        body["chat_template_kwargs"] = {"enable_thinking": True, "thinking": True}
    elif args.no_think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {"Content-Type": "application/json"}
    if os.environ.get("CODING_EVAL_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['CODING_EVAL_API_KEY']}"
    req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(), headers)
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=7200) as resp:
        data = json.load(resp)
    data["_seconds"] = time.monotonic() - start
    return data


REVIEW_SYSTEM = (
    "You are a strict code reviewer. You get a task description and code written by another model.\n"
    "Find real defects only: wrong behavior versus the task, crashes, unhandled edge cases the task implies, security\n"
    "problems, broken commands. Ignore style, naming and missing comments.\n"
    "Answer in at most 10 lines and nothing else: either the single word OK, or one line per defect in the form\n"
    "line: problem -> fix"
)


REPLAY: dict[str, dict] = {}  # --replay-first: task id -> stored result whose first attempts are reused
VISIBLE: dict[str, list[str]] = {}  # --visible-tests: task id -> test names whose output the writer sees in live rounds
FEEDBACK_EXTRA: dict[str, str] = {}  # --feedback-extra: task id -> text added to the feedback before the first live round
REVIEW_EXTRA: dict[str, str] = {}  # --review-extra: task id -> text added to the reviewer's input on the replayed draft
LOGPROBS: list[dict] = []  # --logprobs-from: one entry per writer call of the current task, for the side file
COMMENT_STARTS = ("#", "//", "/*", "* ", "*/")
PLACEBO_REVIEW = "A reviewer found problems. Re-check the file against the task and resubmit the complete file."


def review(task_prompt: str, code: str, args, extra: str = "") -> tuple[str, float]:
    """Independent review by another model: sees only the task and the code, answers OK or a few defect lines."""
    if args.review_placebo:
        return PLACEBO_REVIEW, 0.0
    numbered = "\n".join(f"{i:4} {line}" for i, line in enumerate(code.splitlines(), 1))
    ask = f"Task: {task_prompt}\n\n{numbered}" + (f"\n\n{extra}" if extra else "")
    if args.repeat_prompt == "review":
        ask = f"{ask}\n\n{ask}"
    body = {"messages": [{"role": "system", "content": REVIEW_SYSTEM}, {"role": "user", "content": ask}],
            "max_tokens": args.review_max_tokens, "temperature": args.review_temperature, "seed": args.seed,
            "chat_template_kwargs": {"enable_thinking": args.review_think, "thinking": args.review_think}}
    if args.review_model:
        body["model"] = args.review_model
    headers = {"Content-Type": "application/json"}
    if os.environ.get("CODING_EVAL_REVIEW_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['CODING_EVAL_REVIEW_KEY']}"
    req = urllib.request.Request(f"{args.review_url}/v1/chat/completions", json.dumps(body).encode(), headers)
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=7200) as resp:
        data = json.load(resp)
    return (data["choices"][0]["message"].get("content") or "").strip(), time.monotonic() - start


SMOKE_SYSTEM = (
    "You get a programming task and a file written for it. Pick one example from the task text (or a simple valid\n"
    "call it implies) and answer with exactly this and nothing else:\n"
    "```bash\n<one shell command run in a directory holding only the file; create any input it needs inline>\n```\n"
    "```\n<the exact stdout (not stderr) the task requires for that command>\n```\n"
    "exit: <the exit code the task requires>"
)


SMOKE_JUDGE_SYSTEM = (
    "You get a programming task, a shell command run against a file written for it, the stdout and exit code\n"
    "predicted before the run, and what the file actually printed. Decide from the task text alone which one is\n"
    "wrong. Answer with one word: CODE if the actual result breaks the task, EXPECTATION if the prediction does\n"
    "(or both are acceptable)."
)


FF_FIX = ("Before the tests run, a check of your file failed:\n```\n{output}\n```\n{note}Fix the file if it is wrong "
          "(if the check itself expects the wrong thing, keep the behaviour the task asks for) and reply with the "
          "corrected complete `{file}`.")


def run_check(cmd: list[str], work: Path, timeout: int) -> tuple[bool, str]:
    try:
        proc = run_test_cmd(cmd, work, timeout)
    except subprocess.TimeoutExpired:
        return False, f"timed out after {timeout} s"
    return proc.returncode == 0, (proc.stdout + proc.stderr).strip()


def compile_gate(task: dict, code: str) -> tuple[bool, str]:
    """Checks that cannot leak the hidden tests: syntax and compile, plus the module import and shellcheck errors."""
    lang, name = task["lang"], task["file"]
    with tempfile.TemporaryDirectory(prefix=f"ff-{task['id']}-") as tmp:
        work = Path(tmp)
        (work / name).write_text(code)
        if lang == "python":
            steps = [["python3", "-s", "-E", "-m", "py_compile", name],
                     ["python3", "-s", "-E", "-c", f"import {name.removesuffix('.py')}"]]
        elif lang == "bash":
            steps = [["bash", "-n", name]] + ([["shellcheck", "-S", "error", name]] if shutil.which("shellcheck") else [])
        else:
            steps = [["kotlinc", name, "-d", "out"]]
        for cmd in steps:
            ok, out = run_check(cmd, work, 300 if lang == "kotlin" else 20)
            if not ok:
                return False, f"$ {' '.join(cmd)}\n{out}"
    return True, ""


def smoke_plan(task: dict, code: str, args) -> tuple[dict | None, float, int]:
    data = chat(args.url, [{"role": "system", "content": SMOKE_SYSTEM},
                           {"role": "user", "content": smoke_ask(task, code)}], args)
    tokens = data.get("usage", {}).get("completion_tokens") or 0
    return parse_smoke_plan(data["choices"][0]["message"].get("content") or ""), data["_seconds"], tokens


def smoke_ask(task: dict, code: str) -> str:
    return f"Task: {task['prompt'].strip()}\n\nFile `{task['file']}`:\n```\n{code}```"


def parse_smoke_plan(reply: str) -> dict | None:
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.S)
    blocks = re.findall(r"```[^\n]*\n(.*?)```", reply, flags=re.S)
    m = re.search(r"exit:\s*(\d+)", reply)
    if len(blocks) < 2 or not blocks[0].strip() or not m:
        return None
    return {"cmd": blocks[0].strip(), "stdout": blocks[1], "exit": int(m.group(1))}


def smoke_run(task: dict, code: str, plan: dict) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix=f"ff-{task['id']}-") as tmp:
        work = Path(tmp)
        (work / task["file"]).write_text(code)
        (work / task["file"]).chmod(0o755)
        try:
            proc = run_test_cmd(["bash", "-c", plan["cmd"]], work, 20)
        except subprocess.TimeoutExpired:
            return False, f"$ {plan['cmd']}\ntimed out after 20 s"
    got, want = proc.stdout.rstrip(), plan["stdout"].rstrip()
    # whitespace-insensitive: the planner often gets line breaks of its own example wrong (print(a, b) on two lines)
    if got.split() == want.split() and proc.returncode == plan["exit"]:
        return True, ""
    return False, (f"$ {plan['cmd']}\nexpected exit {plan['exit']}, stdout:\n{want}\n"
                   f"got exit {proc.returncode}, stdout:\n{got}\nstderr:\n{proc.stderr.strip()}")


def smoke_judge(task: dict, out: str, args) -> tuple[bool, float, int]:
    """True when the judge blames the code, i.e. the mismatch should go back to the writer."""
    data = chat(args.url, [{"role": "system", "content": SMOKE_JUDGE_SYSTEM},
                           {"role": "user", "content": f"Task: {task['prompt'].strip()}\n\nRun:\n```\n{out}\n```"}],
                args)
    tokens = data.get("usage", {}).get("completion_tokens") or 0
    reply = re.sub(r"<think>.*?</think>", "", data["choices"][0]["message"].get("content") or "", flags=re.S)
    return "EXPECTATION" not in reply.upper(), data["_seconds"], tokens


def fast_feedback(task: dict, code: str, args, state: dict) -> tuple[bool, str, str]:
    """One check round before the hidden tests: the compile gate, then (--feedback smoke) the writer's own example run.
    The example is planned once per attempt in a separate call, so the writer's context stays as without feedback."""
    ok, out = compile_gate(task, code)
    if not ok or args.feedback == "compile" or task["lang"] == "kotlin":
        return ok, "compile", out
    if "plan" not in state:
        state["plan"], seconds, tokens = smoke_plan(task, code, args)
        state["seconds"] += seconds
        state["tokens"] += tokens
    if state["plan"] is None:
        return True, "smoke", "no usable example plan"
    ok, out = smoke_run(task, code, state["plan"])
    if not ok and args.feedback == "smoke-judged":
        code_wrong, seconds, tokens = smoke_judge(task, out, args)
        state["seconds"] += seconds
        state["tokens"] += tokens
        if not code_wrong:
            return True, "smoke", f"judge: expectation wrong\n{out}"
    return ok, "smoke", out


def check_and_fix(task: dict, code, reply: str, capped: bool, messages: list[dict], data: dict, reviewed, args):
    checks = []
    state = {"seconds": 0.0, "tokens": 0}
    for rnd in range(args.feedback_rounds + 1):
        if code is None:
            break
        ok, stage, out = fast_feedback(task, code, args, state)
        checks.append({"stage": stage, "ok": ok, "output": out[-500:]})
        if ok or rnd == args.feedback_rounds:
            break
        note = ""
        if args.review_url and args.review_when == "ff-fail" and reviewed is None:
            verdict, review_seconds = review(f"{task['prompt'].strip()}\n\nA check of this file failed:\n"
                                             f"{out[-FEEDBACK_CHARS:]}", code, args)
            reviewed = {"verdict": verdict, "seconds": round(review_seconds, 1)}
            state["seconds"] += review_seconds
            if verdict.rstrip(".").upper() != "OK":
                note = f"A reviewer who saw the failure reported:\n```\n{verdict}\n```\n"
        messages += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": FF_FIX.format(output=out[-FEEDBACK_CHARS:], note=note,
                                                               file=task["file"])}]
        fixed = chat(args.url, messages, args)
        state["seconds"] += fixed["_seconds"]
        state["tokens"] += fixed.get("usage", {}).get("completion_tokens") or 0
        reply = fixed["choices"][0]["message"].get("content") or ""
        capped = fixed["choices"][0].get("finish_reason") == "length"
        code = extract_code(reply)
    data["_seconds"] += state["seconds"]
    data.setdefault("usage", {})["completion_tokens"] = \
        (data["usage"].get("completion_tokens") or 0) + state["tokens"]
    return code, reply, capped, reviewed, checks


@cache
def context_pad(pad_dir: str, tokens: int) -> str:
    """About `tokens` tokens (3.5 characters each) of text files from pad_dir, in sorted path order, so every task and
    run gets the same filler; the real count is in each attempt's prompt_tokens."""
    want, parts, size = int(tokens * 3.5), [], 0
    for path in sorted(Path(pad_dir).rglob("*")):
        if size >= want:
            break
        if not path.is_file() or path.suffix not in PAD_SUFFIXES:
            continue
        text = path.read_text(errors="replace")
        chunk = f"--- {path.relative_to(pad_dir)}\n{text[:want - size]}\n"
        parts.append(chunk)
        size += len(chunk)
    if size < want:
        raise SystemExit(f"--pad-dir {pad_dir} holds only {size} characters of text, {want} needed")
    return "".join(parts)


PAD_SUFFIXES = {".py", ".sh", ".md", ".txt", ".toml", ".c", ".h", ".cpp", ".rs", ".go", ".js", ".ts", ".kt", ".java"}
PROMPT_PAD_NOTE = "\n\nThe text below is unrelated filler. Ignore it and do the task above.\n"
PAD_INTRO = "Other files of the repository, for context only (the task below does not concern them):\n```\n{pad}```\n\n"


def solve(task: dict, args) -> dict:
    prompt = f"{task['prompt'].strip()}\n\nWrite the file `{task['file']}`."
    if args.context_pad:
        prompt = PAD_INTRO.format(pad=context_pad(args.pad_dir, args.context_pad)) + prompt
    if args.pad_prompt:
        # as many characters as --repeat-prompt adds (a blank line and the prompt again)
        filler = Path(args.pad_prompt).read_text()[:len(prompt) + 2 - len(PROMPT_PAD_NOTE)]
        if len(filler) < len(prompt) + 2 - len(PROMPT_PAD_NOTE):
            raise SystemExit(f"--pad-prompt {args.pad_prompt} is shorter than the prompt of {task['id']}")
        prompt += PROMPT_PAD_NOTE + filler
    system = SYSTEM + (f"\n\n{Path(args.system_extra).read_text().strip()}" if args.system_extra else "")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    attempts = []
    stored = REPLAY[task["id"]]["attempts"] if REPLAY else []
    n_replay = min(args.replay_attempts, len(stored)) if REPLAY else 0
    snapshots, best = [], None  # --keep-best: messages after each failed attempt; index of the best attempt so far
    probes = None  # --probe-url: the inputs, written once per task
    for attempt in range(args.attempts):
        replayed = attempt < n_replay
        draft = args.replay_draft and attempt == n_replay and attempt < len(stored)
        want_lp = bool(args.logprobs_from) and not replayed and attempt + 1 >= args.logprobs_from
        try:
            if replayed or draft:
                old = stored[attempt]
                data = {"choices": [{"message": {"content": old["reply"]},
                                     "finish_reason": "length" if old.get("capped") else "stop"}],
                        "usage": {"completion_tokens": old.get("completion_tokens"),
                                  "prompt_tokens": old.get("prompt_tokens")},
                        "_seconds": 0.0 if draft else old["seconds"]}
            else:
                data = chat(args.url, messages, args, think=args.think_retry and attempt > 0, logprobs=want_lp)
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            # a runaway earlier reply can push the retry prompt past the server context: a failed attempt, not a crash
            if e.code != 400 or "context" not in body:
                raise
            attempts.append({"passed": False, "capped": True, "output": f"server rejected the request: {body[:300]}",
                             "seconds": 0.0, "completion_tokens": 0, "reply": ""})
            break
        choice = data["choices"][0]
        if want_lp:
            keep_logprobs(task["id"], attempt, "write", choice)
        reply = choice["message"].get("content") or ""
        capped = choice.get("finish_reason") == "length"
        code = extract_code(reply)
        reviewed = stored[attempt].get("review") if replayed else None
        draft_checks = []
        if args.feedback_before_review and code is not None and not replayed:
            code, reply, capped, reviewed, draft_checks = check_and_fix(task, code, reply, capped, messages, data,
                                                                        reviewed, args)
        if code is not None and (args.review_url or args.review_placebo) and args.review_when == "always" and not replayed:
            extra = REVIEW_EXTRA.get(task["id"], "") if draft else ""
            marks = {}
            if args.review_marks:
                found = least_sure_lines(reply, (choice.get("logprobs") or {}).get("content"), args.review_marks)
                if isinstance(found, str):
                    marks = {"marks_missing": found}
                else:
                    marks = {"marks": found[0]}
                    extra = found[1]
            verdict, review_seconds = review(task["prompt"].strip(), code, args, extra)
            reviewed = {"verdict": verdict, "seconds": round(review_seconds, 1), **({"extra": extra} if extra else {}),
                        **marks}
            data["_seconds"] += review_seconds
            if verdict.rstrip(".").upper() != "OK":
                if args.test_draft:
                    reviewed.update(draft_passed=run_tests(task, code)[0], draft_reply=reply)
                messages += [{"role": "assistant", "content": reply},
                             {"role": "user", "content": f"A reviewer reported:\n```\n{verdict}\n```\nFix the real defects "
                                                         f"(ignore findings that are wrong) and reply with the corrected "
                                                         f"complete `{task['file']}`."}]
                revised = chat(args.url, messages, args, logprobs=want_lp)
                data["_seconds"] += revised["_seconds"]
                if want_lp:
                    keep_logprobs(task["id"], attempt, "revise", revised["choices"][0])
                reply = revised["choices"][0]["message"].get("content") or ""
                capped = revised["choices"][0].get("finish_reason") == "length"
                code = extract_code(reply)
        checks = []
        if args.feedback != "off" and not replayed:
            code, reply, capped, reviewed, checks = check_and_fix(task, code, reply, capped, messages, data, reviewed,
                                                                  args)
        per_test = [] if task["id"] in VISIBLE or args.test_report else None
        bad_rows = []
        if code is None:
            passed = False
            output = f"reply cut off at --max-tokens {args.max_tokens}" if capped else "no fenced code block in the reply"
        else:
            passed, output = run_tests(task, code, report=per_test, skipped=bad_rows)
        usage = data.get("usage", {})
        attempts.append({"passed": passed, "capped": capped, "output": output[-FEEDBACK_CHARS:],
                         "seconds": round(data["_seconds"], 1),
                         "completion_tokens": usage.get("completion_tokens"),
                         "prompt_tokens": usage.get("prompt_tokens"), "reply": reply,
                         **({"cached_tokens": usage["prompt_tokens_details"].get("cached_tokens")}
                            if usage.get("prompt_tokens_details") else {}),
                         **({"review": reviewed} if reviewed else {}), **({"feedback": checks} if checks else {}),
                         **({"feedback_draft": draft_checks} if draft_checks else {})})
        if replayed:
            attempts[-1]["replayed"] = True
        if draft:
            attempts[-1]["draft_replayed"] = {"reply": stored[attempt]["reply"], "seconds": stored[attempt]["seconds"]}
        if per_test is not None:
            attempts[-1]["tests"] = {name: ok for name, ok, _ in per_test}
        if sum(bad_rows):
            attempts[-1]["report_rows_skipped"] = sum(bad_rows)
        if args.probe_url and not replayed or args.probe_url and attempt + 1 == n_replay:
            # no hidden test output reaches the writer: it sees what its file does on the probe inputs; the run stops
            # when it returns the file unchanged (the hidden tests only score)
            if attempt >= max(n_replay, 1) and code is not None and code.strip() == (extract_code(attempts[-2]["reply"]) or "").strip():
                attempts[-1]["unchanged"] = True
                break
            if attempt == args.attempts - 1:
                break
            if code is None:
                ask = f"{output}\nReply with the complete `{task['file']}`."
            else:
                if probes is None:
                    probes = make_probes(task, args)
                if not probes["inputs"]:
                    break
                attempts[-1]["probe_runs"] = run_probes(task, code, probes["inputs"])
                ask = PROBE_FIX.format(runs=probe_text(attempts[-1]["probe_runs"]), file=task["file"])
            messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": ask}]
            continue
        if passed:
            break
        feedback = output
        if task["id"] in VISIBLE and attempt + 1 >= n_replay and attempt < args.attempts - 1:
            # the next round is live: it sees only the visible tests; when they all pass the run stops as it would
            # without hidden tests
            if code is not None:
                visible_ok, feedback = run_tests(task, code, only=VISIBLE[task["id"]])
                attempts[-1]["visible_output"] = feedback[-FEEDBACK_CHARS:]
                if visible_ok:
                    attempts[-1]["visible_passed"] = True
                    break
        note = ""
        if (args.review_when == "test-fail" and code is not None and attempt < args.attempts - 1
                and attempt + 1 >= n_replay):
            verdict, review_seconds = review(f"{task['prompt'].strip()}\n\nThe tests failed on this file:\n"
                                             f"{output[-FEEDBACK_CHARS:]}", code, args)
            attempts[-1]["review_after_tests"] = {"verdict": verdict, "seconds": round(review_seconds, 1)}
            attempts[-1]["seconds"] = round(attempts[-1]["seconds"] + review_seconds, 1)
            if verdict.rstrip(".").upper() != "OK":
                note = f"A reviewer who saw the failure reported:\n```\n{verdict}\n```\n"
        if attempt + 1 == n_replay and task["id"] in FEEDBACK_EXTRA:
            note += FEEDBACK_EXTRA[task["id"]].strip() + "\n"
            attempts[-1]["feedback_extra"] = FEEDBACK_EXTRA[task["id"]].strip()
        cut = FEEDBACK_CHARS
        if args.regressed_tests and attempt + 1 >= n_replay and attempt < args.attempts - 1:
            names, block = regressed_note(attempts)
            if block:
                note += block + "\n"
                cut = max(cut - len(block) - 1, FEEDBACK_FLOOR)
                attempts[-1]["regressed"] = names
        if args.fresh_start and attempt + 1 == n_replay:
            messages = [messages[0], {"role": "user", "content": f"{prompt}\n\n{FRESH_NOTE.format(output=feedback[-cut:])}"}]
            attempts[-1]["fresh_start"] = True
            continue
        messages += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": f"The tests failed:\n```\n{feedback[-cut:]}\n```\n{note}"
                                                 f"Reply with the corrected complete `{task['file']}`."}]
        snapshots.append(list(messages))
        kb = stored[attempt].get("keep_best") if args.keep_best and replayed and attempt + 1 < n_replay else None
        if kb:
            # replaying a run that had the guard: its later replies came from the best attempt's history
            messages = list(snapshots[kb["back_to_attempt"] - 1])
            attempts[-1]["keep_best"] = kb
        if best is None or test_fraction(attempts[-1]) >= test_fraction(attempts[best]):
            best = attempt
        elif args.keep_best and n_replay <= attempt + 1 < args.attempts:
            # the next round starts from the best version so far and its failing output, not from this rewrite
            messages = list(snapshots[best])
            attempts[-1]["keep_best"] = {"back_to_attempt": best + 1}
    return {"id": task["id"], "lang": task["lang"], "attempts": attempts, **({"probes": probes} if probes else {})}


def regressed_note(attempts: list[dict]) -> tuple[list[str], str]:
    """Tests that passed in an earlier attempt and fail in the last one, and the note naming at most REGRESSED_NAMES
    of them. Nothing when no test ran in the last attempt (crash, compile error, no code): its output says why."""
    now = attempts[-1].get("tests")
    if not now:
        return [], ""
    names = sorted({n for a in attempts[:-1] for n, ok in a.get("tests", {}).items() if ok}
                   - {n for n, ok in now.items() if ok})
    if not names:
        return [], ""
    shown = ", ".join(names[:REGRESSED_NAMES])
    more = f" and {len(names) - REGRESSED_NAMES} more" if len(names) > REGRESSED_NAMES else ""
    return names, f"These tests passed in an earlier round and fail now: {shown}{more}."


def least_sure_lines(reply: str, content: list[dict] | None, n: int) -> tuple[list[int], str] | str:
    """The n lines of the reply's last code block (as the reviewer numbers them) with the lowest mean token logprob,
    blank and comment-only lines left out, and the sentence naming them for the reviewer; or why there are none."""
    if not content:
        return "no logprobs in the reply"
    # the reply has the think tags removed (the model can still think under --no-think); the tokens keep them
    tokens = [(t["token"].replace("<think>", "").replace("</think>", ""), t["logprob"]) for t in content]
    starts, pos, i = [], 0, 0
    while i < len(tokens) and pos < len(reply):
        tok = tokens[i][0]
        if "\ufffd" not in tok:
            if not reply.startswith(tok, pos):
                return "token text does not match the reply"
            starts.append(pos)
            pos += len(tok)
            i += 1
            continue
        # byte tokens of a split multi-byte character decode to U+FFFD each: the run covers the reply characters up
        # to where the next whole token matches
        j = i
        while j < len(tokens) and "\ufffd" in tokens[j][0]:
            j += 1
        nxt = tokens[j][0] if j < len(tokens) else ""
        end = reply.find(nxt, pos + 1) if nxt else len(reply)
        if end < 0 or end - pos > 4 * (j - i):
            return "token text does not match the reply"
        starts.extend([pos] * (j - i))
        pos, i = end, j
    if pos < len(reply):
        return "token text does not match the reply"
    clean = re.sub(r"<think>.*?</think>", lambda m: " " * len(m[0]), reply, flags=re.S)
    blocks = list(re.finditer(r"```[^\n]*\n(.*?)```", clean, flags=re.S))
    if not blocks:
        return "no fenced code block"
    start, end = blocks[-1].span(1)
    src = reply[start:end].split("\n")
    lines: dict[int, list[float]] = {}
    for p, (_, lp) in zip(starts, tokens):
        if start <= p < end:
            lines.setdefault(reply.count("\n", start, p), []).append(lp)
    lines = {k: v for k, v in lines.items() if src[k].strip() and not src[k].strip().startswith(COMMENT_STARTS)}
    if not lines:
        return "no scored code lines"
    worst = sorted(sorted(lines, key=lambda k: sum(lines[k]) / len(lines[k]))[:n])
    shown = "; ".join(f"line {k + 1}: `{src[k].strip()}`" for k in worst)
    return ([k + 1 for k in worst], f"The writer was least sure about these {len(worst)} lines when writing the file. "
                                    f"Check them first, then the rest: {shown}.")


def keep_logprobs(task_id: str, attempt: int, call: str, choice: dict):
    content = (choice.get("logprobs") or {}).get("content")
    LOGPROBS.append({"task": task_id, "attempt": attempt + 1, "call": call,
                     "logprobs": [[t.get("token"), t.get("logprob")] for t in content] if content else None})


FRESH_NOTE = "An earlier attempt failed these tests:\n```\n{output}\n```\nWrite the file again from the start."
PROBE_SYSTEM = (
    "You get a programming task. Write up to {n} inputs that exercise the cases the task text names, edge cases and "
    "error cases first. Do not write expected results and do not write a solution. Answer with one fenced ```json "
    "block holding a JSON list and nothing else. {form}"
)
PROBE_FORMS = {
    "python": "Each item is {{\"code\": \"<Python lines>\"}}. The lines run after `from {mod} import *` in an empty "
              "directory (create any files the input needs in the code); if the last line is an expression, its value "
              "is printed with repr().",
    "bash": "Each item is {{\"args\": [<arguments>], \"stdin\": \"<text or empty>\", \"files\": {{\"<relative path>\": "
            "\"<content>\"}}, \"setup\": \"<bash commands or empty>\"}}. The harness creates the files and runs the "
            "setup commands in an empty directory, then runs `bash {file} <arguments>` there with the stdin.",
    "kotlin": "Each item is {{\"code\": \"<Kotlin statements>\"}}. The statements are the body of a function in the "
              "default package, compiled together with `{file}`; the value of the last line is printed with println. "
              "Standard library only.",
}
PROBE_FIX = ("Here is what your file does on these inputs:\n\n{runs}\n\nCompare each result with the task text. If one "
             "is wrong, fix the file and reply with the corrected complete `{file}`. If all are right, return the file "
             "unchanged.")
PROBE_TIMEOUT = 10
PROBE_CHARS = 600


def make_probes(task: dict, args) -> dict:
    """Inputs written by --probe-url from the task text alone (once per task, the same for every round)."""
    form = PROBE_FORMS[task["lang"]].format(mod=Path(task["file"]).stem, file=task["file"])
    body = {"messages": [{"role": "system", "content": PROBE_SYSTEM.format(n=args.probe_count, form=form)},
                         {"role": "user", "content": f"Task: {task['prompt'].strip()}"}],
            "max_tokens": args.probe_max_tokens, "temperature": args.review_temperature, "seed": args.seed,
            "chat_template_kwargs": {"enable_thinking": False, "thinking": False}}
    if args.probe_model:
        body["model"] = args.probe_model
    headers = {"Content-Type": "application/json"}
    if os.environ.get("CODING_EVAL_PROBE_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['CODING_EVAL_PROBE_KEY']}"
    req = urllib.request.Request(f"{args.probe_url}/v1/chat/completions", json.dumps(body).encode(), headers)
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=7200) as resp:
        data = json.load(resp)
    reply = data["choices"][0]["message"].get("content") or ""
    out = {"reply": reply, "seconds": round(time.monotonic() - start, 1), "inputs": []}
    try:
        items = json.loads(extract_code(reply) or reply)
    except json.JSONDecodeError as e:
        return {**out, "error": f"not JSON: {e}"}
    key = "args" if task["lang"] == "bash" else "code"
    ok = [i for i in items if isinstance(i, dict) and key in i] if isinstance(items, list) else []
    if len(ok) != (len(items) if isinstance(items, list) else -1):
        out["error"] = f"{len(ok)} usable items"
    return {**out, "inputs": ok[:args.probe_count]}


KOTLIN_PROBE = "fun ceProbe{i}(): Any? = run {{\n{code}\n}}\n"


def kotlin_probe_jar(task: dict, code: str, inputs: list[dict], base: Path, name: str) -> Path | str:
    """The file and a main that runs input number args[0], compiled to one jar; or the compiler output."""
    src = base / f"k{name}"
    src.mkdir()
    (src / task["file"]).write_text(code)
    calls = "".join(f"        \"{i}\" -> ceProbe{i}()\n" for i in range(len(inputs)))
    (src / "CeProbe.kt").write_text("".join(KOTLIN_PROBE.format(i=i, code=p["code"]) for i, p in enumerate(inputs))
                                    + f"fun main(args: Array<String>) {{\n    println(when (args[0]) {{\n{calls}"
                                    "        else -> null\n    })\n}\n")
    ok, out = run_check(["kotlinc", task["file"], "CeProbe.kt", "-include-runtime", "-nowarn", "-d", "p.jar"], src, 300)
    return src / "p.jar" if ok and (src / "p.jar").exists() else out


def run_probes(task: dict, code: str, inputs: list[dict]) -> list[dict]:
    """Each input run against the file in its own empty directory: exit code, stdout and stderr (cut)."""
    runs = []
    with tempfile.TemporaryDirectory(prefix=f"probe-{task['id']}-") as tmp:
        base = Path(tmp)
        jar = None
        if task["lang"] == "kotlin":
            jar = kotlin_probe_jar(task, code, inputs, base, "all")
            if isinstance(jar, str):
                # one input that does not compile should not hide the others: compile each alone
                jars = [kotlin_probe_jar(task, code, [p], base, str(i)) for i, p in enumerate(inputs)]
        for i, p in enumerate(inputs):
            work = base / f"in{i}"
            work.mkdir()
            stdin = None
            if task["lang"] == "python":
                (work / task["file"]).write_text(code)
                (work / "ce_probe.py").write_text(PYTHON_PROBE.format(mod=Path(task["file"]).stem))
                (work / "ce_input.py").write_text(str(p["code"]))
                cmd = ["python3", "-s", "-E", "ce_probe.py"]
            elif task["lang"] == "bash":
                (work / task["file"]).write_text(code)
                files = p.get("files") or {}
                for name, text in (files.items() if isinstance(files, dict) else []):
                    path = (work / str(name)).resolve()
                    if work.resolve() in path.parents:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(str(text))
                if p.get("setup"):
                    ok, out = run_check(["bash", "-c", str(p["setup"])], work, PROBE_TIMEOUT)
                    if not ok:
                        runs.append({"input": p, "exit": None, "stdout": "", "stderr": f"setup failed:\n{out[-PROBE_CHARS:]}"})
                        continue
                cmd = ["bash", task["file"], *map(str, p["args"] if isinstance(p["args"], list) else [p["args"]])]
                stdin = str(p.get("stdin") or "")
            else:
                one = jar if not isinstance(jar, str) else jars[i]
                if isinstance(one, str):
                    runs.append({"input": p, "exit": None, "stdout": "", "stderr": f"compile error:\n{one[-PROBE_CHARS:]}"})
                    continue
                cmd = ["java", "-jar", str(one), str(i if one is jar else 0)]
            try:
                proc = subprocess.Popen(cmd, cwd=work, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True, start_new_session=True)
                try:
                    out, err = proc.communicate(stdin, timeout=PROBE_TIMEOUT)
                    rc = proc.returncode
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    out, err = proc.communicate()
                    rc, err = None, f"{err}\ntimed out after {PROBE_TIMEOUT} s"
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            runs.append({"input": p, "exit": rc, "stdout": out[-PROBE_CHARS:], "stderr": err[-PROBE_CHARS:]})
    return runs


PYTHON_PROBE = """import ast
from {mod} import *
src = open("ce_input.py").read()
tree = ast.parse(src)
last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
exec(compile(tree, "ce_input.py", "exec"))
if last is not None:
    print(repr(eval(compile(ast.Expression(last.value), "ce_input.py", "eval"))))
"""


def probe_text(runs: list[dict]) -> str:
    parts = []
    for k, r in enumerate(runs, 1):
        p = r["input"]
        if "code" in p:
            shown = f"```\n{p['code']}\n```"
        else:
            shown = f"arguments: {json.dumps(p.get('args'))}"
            for name, text in (p["files"].items() if isinstance(p.get("files"), dict) else []):
                shown += f"\nfile {name}:\n```\n{text}\n```"
            if p.get("setup"):
                shown += f"\nsetup: `{p['setup']}`"
            if p.get("stdin"):
                shown += f"\nstdin:\n```\n{p['stdin']}\n```"
        if r["exit"] is not None:
            result = f"exit code {r['exit']}"
        elif r["stderr"].startswith(("setup failed", "compile error")):
            result = "this input could not be run"
        else:
            result = "did not finish"
        parts.append(f"Input {k}:\n{shown}\nResult: {result}\nstdout:\n```\n{r['stdout']}\n```\n"
                     f"stderr:\n```\n{r['stderr']}\n```")
    return "\n\n".join(parts)


def test_fraction(attempt: dict) -> float:
    if attempt["passed"]:
        return 1.0
    m = re.findall(r"^(\d+)/(\d+) passed$", attempt["output"], flags=re.M)
    return int(m[-1][0]) / int(m[-1][1]) if m and int(m[-1][1]) else 0.0


def summarize(results: list[dict], attempts: int) -> dict:
    by_lang: dict[str, dict] = {}
    for r in results:
        for key in ("all", r["lang"]):
            s = by_lang.setdefault(key, {"tasks": 0, **{f"pass@{k}": 0 for k in range(1, attempts + 1)},
                                         **{f"tests@{k}": 0.0 for k in range(1, attempts + 1)},
                                         "final_pass": 0, "final_tests": 0.0,
                                         "capped": 0, "seconds": 0.0, "completion_tokens": 0})
            s["tasks"] += 1
            # the file a run ends with; differs from pass@k when a run goes on after a pass (--probe-url)
            s["final_pass"] += r["attempts"][-1]["passed"]
            s["final_tests"] = round(s["final_tests"] + test_fraction(r["attempts"][-1]), 3)
            for k in range(1, attempts + 1):
                s[f"pass@{k}"] += any(a["passed"] for a in r["attempts"][:k])
                s[f"tests@{k}"] = round(s[f"tests@{k}"] + max(test_fraction(a) for a in r["attempts"][:k]), 3)
            s["capped"] += sum(a.get("capped", False) for a in r["attempts"])
            s["seconds"] = round(s["seconds"] + sum(a["seconds"] for a in r["attempts"]), 1)
            s["completion_tokens"] += sum(a["completion_tokens"] or 0 for a in r["attempts"])
    return by_lang


def main():
    parser = argparse.ArgumentParser(description="Coding eval against an OpenAI-compatible llama-server endpoint.")
    parser.add_argument("--url", help="e.g. http://127.0.0.1:8082")
    parser.add_argument("--model", help="model name for router-mode servers")
    parser.add_argument("--label", default="run", help="result file suffix")
    parser.add_argument("--tasks", default="*", help="glob over task ids")
    parser.add_argument("--exclude", help="glob over task ids to skip, e.g. '*_e_*'")
    parser.add_argument("--task-dir", default=str(ROOT / "tasks"), help="directory holding the task folders")
    parser.add_argument("--langs", default="python,bash")
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    for key in SAMPLING:
        parser.add_argument(f"--{key.replace('_', '-')}", type=int if key == "top_k" else float,
                            help="sent to the server only when given")
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--review-url", help="reviewer endpoint: each attempt's code is reviewed and revised once "
                                             "before the tests run (key: env CODING_EVAL_REVIEW_KEY)")
    parser.add_argument("--review-model", help="reviewer model name for router-mode servers")
    parser.add_argument("--review-think", action="store_true",
                        help="reviewer in thinking mode (raise --review-max-tokens; the verdict format is unchanged)")
    parser.add_argument("--review-max-tokens", type=int, default=600)
    parser.add_argument("--review-temperature", type=float, default=0.2)
    parser.add_argument("--feedback", choices=("off", "compile", "smoke", "smoke-judged"), default="off",
                        help="checks before the hidden tests, failures go back to the writer: compile = syntax/compile "
                             "gate; smoke = gate, then one example run the writer plans in a separate call; smoke-judged = "
                             "smoke, but a separate call decides from the task text whether a mismatch is the code's "
                             "fault, and only then it goes back to the writer")
    parser.add_argument("--feedback-rounds", type=int, default=2, help="fix turns per attempt for --feedback")
    parser.add_argument("--feedback-before-review", action="store_true",
                        help="also run the --feedback checks (and fix turns) on the draft before the review, so the "
                             "reviewer sees a file that passed them; recorded as feedback_draft")
    parser.add_argument("--review-when", choices=("always", "ff-fail", "test-fail"), default="always",
                        help="ff-fail: review only when a --feedback check fails; the reviewer also sees the failure. "
                             "test-fail: no review before the tests; after a failed attempt the reviewer sees the code "
                             "and the test output, and its verdict goes into the retry message")
    parser.add_argument("--replay-first", metavar="RESULT_JSON",
                        help="reuse attempt 1 of a stored solo run without review or feedback (its reply, re-tested "
                             "with the current tests, and its time); only later attempts call the model")
    parser.add_argument("--replay-attempts", type=int, default=1, metavar="K",
                        help="with --replay-first: reuse the first K attempts (their replies, review verdicts and "
                             "times; replies re-tested). K >= 2 needs a stored run with the same review and feedback "
                             "settings; the writer's history holds each replayed attempt's final reply and test output")
    parser.add_argument("--keep-best", action="store_true",
                        help="when an attempt passes fewer hidden tests than the best so far, the next attempt starts "
                             "from the best attempt's reply and test output (recorded as keep_best)")
    parser.add_argument("--logprobs-from", type=int, default=0, metavar="N",
                        help="request token logprobs for the writer calls of attempts N and later; stored in "
                             "<result>-logprobs.jsonl next to the result")
    parser.add_argument("--visible-tests", metavar="JSON",
                        help="{task id: {\"visible\": [test names]}}: after the replayed attempts the writer sees only "
                             "the output of these tests (a run stops when they all pass); scoring uses all tests, and "
                             "each attempt records per-test results")
    parser.add_argument("--test-report", action="store_true",
                        help="record each attempt's per-test results (the helpers' CE_TEST_REPORT) as `tests`")
    parser.add_argument("--feedback-extra", metavar="JSON",
                        help="{task id: text}: added to the test feedback that leads into the first live attempt")
    parser.add_argument("--replay-draft", action="store_true",
                        help="with --replay-first: the stored reply of the first attempt after the replayed ones is "
                             "the draft of a live attempt (no writer call; review and revision run live on it, its own "
                             "time is not counted); recorded as draft_replayed")
    parser.add_argument("--review-extra", metavar="JSON",
                        help="with --replay-draft: {task id: text} added at the end of the reviewer's input on the draft")
    parser.add_argument("--review-marks", type=int, default=0, metavar="N",
                        help="name the N lines of each live draft the writer was least sure about (lowest mean token "
                             "logprob of the draft call; blank and comment-only lines left out) at the end of the "
                             "reviewer's input; needs --logprobs-from 1 and --review-when always; recorded as marks, "
                             "or marks_missing with the reason")
    parser.add_argument("--test-draft", action="store_true",
                        help="when a review leads to a revision, run the hidden tests on the draft first (not shown to "
                             "anyone, not timed); recorded in the review as draft_passed and draft_reply")
    parser.add_argument("--fresh-start", action="store_true",
                        help="with --replay-first: the first live attempt starts a new conversation, the task and a note "
                             "with the last replayed attempt's failing test output (FRESH_NOTE), no earlier code")
    parser.add_argument("--regressed-tests", action="store_true",
                        help="feedback into a live attempt ends with the names of the tests that passed in an earlier "
                             "attempt and fail now, within the usual size limit (recorded as regressed; implies "
                             "--test-report)")
    parser.add_argument("--probe-url", help="no hidden test output reaches the writer: this model writes up to "
                                            "--probe-count inputs from the task text once per task; after each attempt "
                                            "the writer sees what its file does on them; a run stops when the writer "
                                            "returns the file unchanged; the hidden tests only score (key: env "
                                            "CODING_EVAL_PROBE_KEY)")
    parser.add_argument("--probe-model", help="probe model name for router-mode servers")
    parser.add_argument("--probe-key-file", help="file with the API key for --probe-url")
    parser.add_argument("--probe-count", type=int, default=8)
    parser.add_argument("--probe-max-tokens", type=int, default=3000)
    parser.add_argument("--out-dir", default=str(ROOT / "results"), help="where result files go")
    parser.add_argument("--system-extra", help="file whose text is appended to the writer's system prompt (rules)")
    parser.add_argument("--review-placebo", action="store_true",
                        help="no reviewer call: every reviewed attempt gets the fixed PLACEBO_REVIEW text as the "
                             "verdict, so the writer re-checks without any defect named (needs no --review-url)")
    parser.add_argument("--context-pad", type=int, default=0, metavar="TOKENS",
                        help="put about TOKENS tokens of unrelated text from --pad-dir in front of the task")
    parser.add_argument("--pad-dir", help="directory whose text files fill --context-pad (sorted path order)")
    parser.add_argument("--repeat-prompt", choices=("first", "all", "review"),
                        help="send a user message twice, a blank line apart: the writer's first prompt (first), every "
                             "writer message (all, each round's new message is repeated once), or the reviewer's input")
    parser.add_argument("--pad-prompt", metavar="FILE",
                        help="add to the writer's first prompt a note and as many characters of FILE as "
                             "--repeat-prompt first would add (length control)")
    parser.add_argument("--think-retry", action="store_true",
                        help="thinking on for the first writer call of attempts 2+ (both template keys), off otherwise")
    parser.add_argument("--meta", action="append", default=[], metavar="KEY=VALUE",
                        help="recorded in the result file's meta, e.g. engine=kt build=fp8 (repeatable)")
    parser.add_argument("--no-think", action="store_true", help="send chat_template_kwargs.enable_thinking=false")
    parser.add_argument("--key-file", help="file with the API key for --url (instead of env CODING_EVAL_API_KEY)")
    parser.add_argument("--review-key-file",
                        help="file with the API key for --review-url (instead of env CODING_EVAL_REVIEW_KEY)")
    parser.add_argument("--ref", action="store_true", help="check reference solutions instead of querying a model")
    parser.add_argument("--rescore", metavar="RESULT_JSON",
                        help="re-run the current tests on the code stored in a result file (no model calls)")
    args = parser.parse_args()
    if args.review_when == "ff-fail" and (args.feedback == "off" or not args.review_url):
        parser.error("--review-when ff-fail needs --feedback and --review-url")
    if args.feedback_before_review and (args.feedback == "off" or not args.review_url or args.review_when != "always"):
        parser.error("--feedback-before-review needs --feedback, --review-url and --review-when always")
    if args.review_placebo and (args.review_url or args.review_when == "ff-fail"):
        parser.error("--review-placebo replaces the reviewer: drop --review-url; not with --review-when ff-fail")
    if args.review_when == "test-fail" and not (args.review_url or args.review_placebo):
        parser.error("--review-when test-fail needs --review-url or --review-placebo")
    if bool(args.context_pad) != bool(args.pad_dir):
        parser.error("--context-pad and --pad-dir go together")
    if any("=" not in m for m in args.meta):
        parser.error("--meta takes KEY=VALUE")
    if args.replay_first:
        stored = json.loads(Path(args.replay_first).read_text())
        sa = stored["args"]
        if args.replay_attempts <= 1:
            if sa.get("review_url") or sa.get("review_placebo") or (sa.get("feedback") or "off") != "off":
                parser.error("--replay-first needs a solo run without review or --feedback")
        elif args.review_when == "test-fail":
            # this review only runs before live attempts, so the replayed ones come from a run without any review
            if sa.get("review_url") or sa.get("review_placebo") or (sa.get("feedback") or "off") != args.feedback:
                parser.error("--review-when test-fail with --replay-attempts 2+ needs a stored run without review and "
                             "with the same --feedback")
        elif ((sa.get("review_model") if sa.get("review_url") else None) != (args.review_model if args.review_url else None)
              or bool(sa.get("review_placebo")) != args.review_placebo
              or (sa.get("feedback") or "off") != args.feedback or (sa.get("review_when") or "always") != args.review_when):
            parser.error("--replay-attempts 2+ needs a stored run with the same review and --feedback settings")
        REPLAY.update({r["id"]: r for r in stored["results"]})
    if args.visible_tests:
        VISIBLE.update({k: v["visible"] for k, v in json.loads(Path(args.visible_tests).read_text()).items()})
    if args.feedback_extra:
        if not args.replay_first:
            parser.error("--feedback-extra needs --replay-first")
        FEEDBACK_EXTRA.update(json.loads(Path(args.feedback_extra).read_text()))
    if args.replay_draft and not (args.replay_first and (args.review_url or args.review_placebo)
                                  and args.review_when == "always"):
        parser.error("--replay-draft needs --replay-first, a reviewer and --review-when always")
    if args.review_extra:
        if not args.replay_draft:
            parser.error("--review-extra needs --replay-draft")
        REVIEW_EXTRA.update(json.loads(Path(args.review_extra).read_text()))
    if args.review_marks and not (args.logprobs_from == 1 and (args.review_url or args.review_placebo)
                                  and args.review_when == "always" and not args.replay_draft):
        parser.error("--review-marks needs --logprobs-from 1, a reviewer, --review-when always and no --replay-draft")
    if args.fresh_start and (not args.replay_first or args.keep_best or args.review_url or args.visible_tests):
        parser.error("--fresh-start needs --replay-first and no --keep-best, reviewer or --visible-tests")
    if args.regressed_tests:
        args.test_report = True
    if args.probe_url and (args.review_url or args.review_placebo or args.keep_best or args.visible_tests
                           or args.feedback != "off" or args.fresh_start or args.regressed_tests):
        parser.error("--probe-url goes without reviewer, --keep-best, --visible-tests, --feedback, --fresh-start "
                     "and --regressed-tests")
    if args.probe_key_file:
        os.environ["CODING_EVAL_PROBE_KEY"] = Path(args.probe_key_file).read_text().strip()
    if args.replay_attempts > 1 and not args.replay_first:
        parser.error("--replay-attempts needs --replay-first")
    if args.key_file:
        os.environ["CODING_EVAL_API_KEY"] = Path(args.key_file).read_text().strip()
    if args.review_key_file:
        os.environ["CODING_EVAL_REVIEW_KEY"] = Path(args.review_key_file).read_text().strip()

    langs = set(args.langs.split(","))
    for lang in langs:
        tool = RUNNERS[lang][2]
        if shutil.which(tool) is None:
            parser.error(f"--langs {lang} needs `{tool}` on PATH")
    tasks = load_tasks(Path(args.task_dir), args.tasks, langs)
    if args.exclude:
        tasks = [t for t in tasks if not fnmatch.fnmatch(t["id"], args.exclude)]
    if not tasks:
        parser.error("no tasks matched")
    if args.probe_url and (unsupported := sorted({t["lang"] for t in tasks} - PROBE_FORMS.keys())):
        parser.error(f"--probe-url supports {', '.join(PROBE_FORMS)} only; the selected tasks include "
                     f"{', '.join(unsupported)}")
    if REPLAY and (missing := [t["id"] for t in tasks if t["id"] not in REPLAY]):
        parser.error(f"--replay-first has no result for {', '.join(missing)}")

    if args.ref:
        bad = 0
        for task in tasks:
            ref = next(task["dir"].glob("ref.*"))
            passed, output = run_tests(task, ref.read_text())
            bad += not passed
            print(f"{'ok  ' if passed else 'FAIL'} {task['id']}" + ("" if passed else f"\n{output}"))
        print(f"{len(tasks) - bad}/{len(tasks)} reference solutions pass")
        raise SystemExit(1 if bad else 0)

    if args.rescore:
        src = Path(args.rescore)
        data = json.loads(src.read_text())
        by_id = {t["id"]: t for t in tasks}
        results = [r for r in data["results"] if r["id"] in by_id]
        for r in results:
            for a in r["attempts"]:
                code = extract_code(a["reply"])
                if code is not None:
                    a["passed"], output = run_tests(by_id[r["id"]], code)
                    a["output"] = output[-FEEDBACK_CHARS:]
            print(f"{r['id']:<28} {''.join('+' if a['passed'] else '-' for a in r['attempts'])}", flush=True)
        attempts = data["args"]["attempts"]
        data.update(summary=summarize(results, attempts), results=results, rescored_from=src.name,
                    rescore_tools=tool_versions())
        out = src.with_name(f"{src.stem}-rescored.json")
        out.write_text(json.dumps(data, indent=1))
        print_summary(data["summary"], out, final=bool(data["args"].get("probe_url")))
        return

    if not args.url:
        parser.error("--url is required unless --ref or --rescore")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # written after each task, so a host hang loses one task; a rerun with the same label and args resumes from it
    partial = out_dir / f"{args.label}.partial.json"
    logprobs_partial = partial.with_suffix(".logprobs.jsonl")
    saved = json.loads(partial.read_text()) if partial.exists() else {"args": vars(args), "results": []}
    if saved["args"] != vars(args):
        changed = sorted(k for k in set(saved["args"]) | set(vars(args)) if saved["args"].get(k) != vars(args).get(k))
        parser.error(f"{partial} was started with other args ({', '.join(changed)}); finish it with those or move it away")
    results = saved["results"]
    meta = saved.get("meta") or {"started": f"{datetime.now():%Y-%m-%d %H:%M:%S}", **dict(m.split("=", 1) for m in args.meta),
                                 "server": server_info(args.url, os.environ.get("CODING_EVAL_API_KEY")),
                                 **({"review_server": server_info(args.review_url, os.environ.get("CODING_EVAL_REVIEW_KEY"))}
                                    if args.review_url else {}),
                                 "tools": tool_versions()}
    done = {r["id"] for r in results}
    if done:
        print(f"resuming {partial}: {len(done)} tasks done", flush=True)
        meta.setdefault("resumed", []).append(f"{datetime.now():%Y-%m-%d %H:%M:%S} after {len(done)} tasks")
    for task in tasks:
        if task["id"] in done:
            continue
        LOGPROBS.clear()
        r = solve(task, args)
        results.append(r)
        if args.logprobs_from:
            with logprobs_partial.open("a") as f:
                f.writelines(json.dumps(e) + "\n" for e in LOGPROBS)
        tmp = partial.with_suffix(".tmp")
        tmp.write_text(json.dumps({"args": vars(args), "meta": meta, "results": results}, indent=1))
        os.replace(tmp, partial)
        marks = "".join("+" if a["passed"] else "-" for a in r["attempts"])
        print(f"{task['id']:<28} {marks:<3} {sum(a['seconds'] for a in r['attempts']):7.1f} s", flush=True)
    summary = summarize(results, args.attempts)
    out = out_dir / f"{datetime.now():%Y%m%d-%H%M%S}-{args.label}.json"
    out.write_text(json.dumps({"args": vars(args), "meta": meta, "summary": summary, "results": results}, indent=1))
    if logprobs_partial.exists():
        os.replace(logprobs_partial, out.with_name(f"{out.stem}-logprobs.jsonl"))
    partial.unlink(missing_ok=True)
    print_summary(summary, out, final=bool(args.probe_url))


TOOL_COMMANDS = {"python3": ["python3", "--version"], "bash": ["bash", "--version"], "awk": ["awk", "-W", "version"],
                 "kotlinc": ["kotlinc", "-version"], "java": ["java", "-version"], "node": ["node", "--version"],
                 "gcc": ["gcc", "--version"], "g++": ["g++", "--version"],
                 "glslangValidator": ["glslangValidator", "--version"]}


def tool_versions() -> dict[str, str | None]:
    """First line of each test tool's version output (kotlinc: last) with its path; None when it is not on PATH."""
    out = {}
    for name, cmd in TOOL_COMMANDS.items():
        path = shutil.which(cmd[0])
        if path is None:
            out[name] = None
            continue
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        lines = [l for l in (proc.stdout + proc.stderr).splitlines() if l.strip() and not l.startswith("warning:")]
        out[name] = f"{lines[-1 if name == 'kotlinc' else 0].strip()} ({path})"
    return out


def server_info(url: str, key: str | None) -> dict:
    """What the server says it runs: llama.cpp /props (model path, build), SGLang /get_server_info (model path,
    quantization, KV dtype), /v1/models. An endpoint the engine lacks is recorded with its error."""
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    keep = ("model_path", "build_info", "version", "quantization", "kv_cache_dtype", "context_length",
            "chunked_prefill_size", "total_slots", "n_ctx")
    out = {"url": url}
    for path in ("/props", "/get_server_info", "/v1/models"):
        try:
            with urllib.request.urlopen(urllib.request.Request(url + path, headers=headers), timeout=30) as resp:
                data = json.load(resp)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            out[path] = f"error: {e}"
            continue
        if path == "/v1/models":
            out[path] = [m.get("id") for m in data.get("data", [])]
        else:
            flat = {**data, **(data.get("default_generation_settings") or {})}
            out[path] = {k: flat[k] for k in keep if k in flat}
    return out


def print_summary(summary: dict, out: Path, final: bool = False):
    """final: also print final_pass and final_tests (runs that go on after a pass)."""
    keys = ("pass@", "tests@") + (("final_",) if final else ())
    for lang, s in summary.items():
        passes = "  ".join(f"{k} {v}/{s['tasks']}" for k, v in s.items() if k.startswith(keys))
        print(f"{lang:<8} {passes}  {s['seconds']} s  {s['completion_tokens']} tokens  {s['capped']} attempts capped")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

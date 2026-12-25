import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "eval" / "coding" / "run_coding_eval.py"
spec = importlib.util.spec_from_file_location("run_coding_eval", SCRIPT)
ce = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ce)


def attempt(passed, tests=None, output=""):
    a = {"passed": passed, "output": output, "seconds": 1.0, "completion_tokens": 10}
    if tests is not None:
        a["tests"] = tests
    return a


def test_summary_final_pass_counts_the_last_file():
    results = [
        {"id": "a", "lang": "python", "attempts": [attempt(False, output="1/4 passed"), attempt(True),
                                                   attempt(False, output="0/4 passed")]},
        {"id": "b", "lang": "python", "attempts": [attempt(False, output="2/4 passed"), attempt(True)]},
    ]
    s = ce.summarize(results, 3)["all"]
    assert (s["pass@1"], s["pass@2"], s["pass@3"]) == (0, 2, 2)
    assert s["final_pass"] == 1
    assert s["final_tests"] == 1.0


def test_print_summary_shows_final_only_when_asked(capsys):
    summary = ce.summarize([{"id": "a", "lang": "python", "attempts": [attempt(True), attempt(False)]}], 2)
    ce.print_summary(summary, Path("x.json"))
    assert "final_pass" not in capsys.readouterr().out
    ce.print_summary(summary, Path("x.json"), final=True)
    assert "final_pass 0/1" in capsys.readouterr().out


def test_regressed_note_skipped_when_no_test_ran():
    attempts = [attempt(False, {"t1": True, "t2": True}), attempt(False, {})]
    assert ce.regressed_note(attempts) == ([], "")
    assert ce.regressed_note([attempt(False, {"t1": True}), attempt(False)]) == ([], "")


def test_regressed_note_names_three():
    attempts = [attempt(False, {"t1": True, "t2": True, "t3": True, "t4": False}),
                attempt(False, {"t1": False, "t2": False, "t3": False, "t4": True})]
    names, block = ce.regressed_note(attempts)
    assert names == ["t1", "t2", "t3"]
    assert block == "These tests passed in an earlier round and fail now: t1, t2, t3."


def test_regressed_note_caps_forty_at_ten():
    earlier = {f"t{i:02d}": True for i in range(40)}
    attempts = [attempt(False, earlier), attempt(False, {**{n: False for n in earlier}, "other": True})]
    names, block = ce.regressed_note(attempts)
    assert len(names) == 40
    assert block == ("These tests passed in an earlier round and fail now: "
                     + ", ".join(f"t{i:02d}" for i in range(10)) + " and 30 more.")


def test_parse_report_skips_cut_off_rows_and_keeps_tabs_in_names():
    text = "PASS\tfirst\t12\nFAIL\tname\twith tab\t7\nPASS\tcut off\t\nFAIL\tcut\nPA\n"
    rows, skipped = ce.parse_report(text)
    assert rows == [("first", True, 12), ("name\twith tab", False, 7)]
    assert skipped == 3


def test_run_tests_counts_bad_report_rows(tmp_path):
    (tmp_path / "test.sh").write_text('printf "PASS\\tok\\t3\\nFAIL\\tcut" > "$CE_TEST_REPORT"\n')
    task = {"id": "sh_fake", "lang": "bash", "dir": tmp_path, "file": "x.sh"}
    report, skipped = [], []
    passed, _ = ce.run_tests(task, "echo hi\n", report=report, skipped=skipped)
    assert passed
    assert report == [("ok", True, 3)]
    assert skipped == [1]


def test_probe_url_rejects_unsupported_language(tmp_path, monkeypatch, capsys):
    task = tmp_path / "js_fake"
    task.mkdir()
    (task / "task.toml").write_text('lang = "javascript"\nfile = "x.js"\nprompt = "p"\n')
    monkeypatch.setattr(ce.shutil, "which", lambda tool: f"/usr/bin/{tool}")

    def no_calls(*args, **kwargs):
        raise AssertionError("no model call expected")

    monkeypatch.setattr(ce.urllib.request, "urlopen", no_calls)
    monkeypatch.setattr(sys, "argv", ["run_coding_eval.py", "--url", "http://127.0.0.1:1", "--task-dir",
                                      str(tmp_path), "--langs", "javascript", "--probe-url", "http://127.0.0.1:2",
                                      "--out-dir", str(tmp_path / "out")])
    with pytest.raises(SystemExit) as e:
        ce.main()
    assert e.value.code == 2
    assert "--probe-url supports python, bash, kotlin only; the selected tasks include javascript" in capsys.readouterr().err

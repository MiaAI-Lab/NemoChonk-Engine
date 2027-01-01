"""Check the `fanout` command of scripts/build_rank_local.py without a box and without a real ssh.

In print mode the command lines are read. For the rest a stand-in named `ssh` is first on PATH: it
records its arguments and then does what ssh does on a box, on this host and in a folder per box. It
joins the words of the box's command with single spaces and hands that one line to `sh -c`, with its
standard input passed on. So a folder name that the fan-out did not quote is split there as it would be
on a box.

Standard library only.
"""

import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_build_rank_local import make_source  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "scripts" / "build_rank_local.py"
MANIFEST = "rank-local.json"
# Made-up ssh destinations. Their order alone gives the rank: the names carry no number that could.
BOXES = ["north", "user@east", "south", "west", "amber", "birch", "cedar", "dune"]
NO_PROMPT = ["-o", "BatchMode=yes"]

STAND_IN = r'''#!{python}
"""A stand-in for ssh: record the call, then run the box's command on this host, in the box's folder."""
import json
import os
import subprocess
import sys

args = sys.argv[1:]
with open(os.environ["FAKE_SSH_LOG"], "a") as log:
    log.write(json.dumps(args) + "\n")
at = 0
while at < len(args) and args[at].startswith("-"):
    at += 2 if args[at] == "-o" else 1
box, words = args[at], args[at + 1 :]
if box == os.environ.get("FAKE_SSH_FAIL_BOX"):
    sys.stderr.write("stand-in: " + box + " does not answer\n")
    sys.exit(255)
folder = os.path.join(os.environ["FAKE_SSH_ROOT"], box)
os.makedirs(folder, exist_ok=True)
# ssh joins the words with single spaces and the box's shell reads that one line
sys.exit(subprocess.run(["sh", "-c", " ".join(words)], cwd=folder).returncode)
'''


def run_tool(*args, env=None, cwd=None):
    """Run the tool with `args`; return (exit code, stdout, stderr)."""
    done = subprocess.run(
        [sys.executable, str(TOOL), *map(str, args)], capture_output=True, text=True, timeout=300, env=env, cwd=cwd
    )
    return done.returncode, done.stdout, done.stderr


def printed_commands(stdout):
    """Return the ssh argument lists of the printed command lines, each without the ` < <tool>` that feeds standard input."""
    commands = []
    for line in stdout.splitlines():
        command, _, fed = line.rpartition(" < ")
        assert command and shlex.split(fed) == [str(TOOL)], line
        commands.append(shlex.split(command))
    return commands


class FanoutPrintTest(unittest.TestCase):
    def test_one_build_and_one_check_per_box_in_rank_order(self):
        for count in (2, 4, 8):
            with self.subTest(boxes=count):
                boxes = BOXES[:count]
                code, stdout, stderr = run_tool("fanout", "--source", "/made/up", "--out", "/made/up/set", "--print", *boxes)
                self.assertEqual(code, 0, stderr)
                commands = printed_commands(stdout)
                self.assertEqual(len(commands), 2 * count)
                for rank, box in enumerate(boxes):
                    build, check = commands[2 * rank], commands[2 * rank + 1]
                    for command in (build, check):
                        # ssh, the option that forbids a password prompt, the box, then the box's command
                        self.assertEqual(command[:6], ["ssh", *NO_PROMPT, box, "python3", "-"])
                        for word in command:
                            self.assertNotIn(str(REPO), word)
                    self.assertEqual(
                        build[6:], ["build", "--source", "/made/up", "--out", "/made/up/set", "--rank", str(rank), "--ranks", str(count)]
                    )
                    self.assertEqual(check[6:], ["check", "--dir", "/made/up/set", "--source", "/made/up"])

    def test_print_contacts_no_box_and_writes_nothing(self):
        with tempfile.TemporaryDirectory(prefix="fanout-print-") as tmp:
            bin_dir = Path(tmp) / "bin"
            bin_dir.mkdir()
            (bin_dir / "ssh").write_text("#!/bin/sh\necho called > \"$FAKE_SSH_LOG\"\nexit 1\n")
            (bin_dir / "ssh").chmod(0o755)
            work = Path(tmp) / "work"
            work.mkdir()
            env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", FAKE_SSH_LOG=str(Path(tmp) / "log"))
            code, stdout, stderr = run_tool("fanout", "--source", "ckpt", "--out", "set", "--print", "north", "south", env=env, cwd=work)
            self.assertEqual(code, 0, stderr)
            self.assertEqual(len(stdout.splitlines()), 4)
            self.assertFalse((Path(tmp) / "log").exists())
            self.assertEqual(list(work.iterdir()), [])

    def test_other_box_counts_are_refused(self):
        for count in (1, 3):
            with self.subTest(boxes=count):
                code, stdout, stderr = run_tool("fanout", "--source", "/made/up", "--out", "/made/up/set", "--print", *BOXES[:count])
                self.assertNotEqual(code, 0)
                self.assertEqual(stdout, "")
                refusal = [line for line in stderr.splitlines() if "fanout refused" in line]
                self.assertEqual(len(refusal), 1, stderr)
                self.assertIn(f"{count} boxes", refusal[0])
                self.assertIn("2, 4, 8", refusal[0])

    def test_a_box_named_twice_is_refused(self):
        code, stdout, stderr = run_tool("fanout", "--source", "/made/up", "--out", "/made/up/set", "--print", "north", "north")
        self.assertNotEqual(code, 0)
        self.assertEqual(stdout, "")
        self.assertIn("named twice", stderr)

    def test_there_is_no_option_for_the_rank_count(self):
        code, _stdout, stderr = run_tool("fanout", "--source", "/made/up", "--out", "/made/up/set", "--ranks", "4", "--print", *BOXES[:4])
        self.assertNotEqual(code, 0)
        self.assertIn("--ranks", stderr)


class FanoutStandInTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="fanout-test-")
        cls.tmp = Path(cls._tmp.name)
        # A space in the path of the whole checkpoint: it must reach every box as one folder name.
        cls.source = make_source(cls.tmp / "whole ckpt")
        cls.bin = cls.tmp / "bin"
        cls.bin.mkdir()
        (cls.bin / "ssh").write_text(STAND_IN.replace("{python}", sys.executable))
        (cls.bin / "ssh").chmod(0o755)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def fanout(self, label, out, boxes, fail_box=None, print_only=False):
        """Run the fan-out with the stand-in first on PATH; return (exit code, stdout, stderr, recorded calls, root of the box folders)."""
        root = self.tmp / label
        root.mkdir(exist_ok=True)
        log = root / "calls.log"
        env = dict(os.environ, PATH=f"{self.bin}{os.pathsep}{os.environ['PATH']}", FAKE_SSH_LOG=str(log), FAKE_SSH_ROOT=str(root / "boxes"))
        if fail_box:
            env["FAKE_SSH_FAIL_BOX"] = fail_box
        args = ["fanout", "--source", self.source, "--out", out, *(["--print"] if print_only else []), *boxes]
        code, stdout, stderr = run_tool(*args, env=env)
        calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return code, stdout, stderr, calls, root / "boxes"

    def test_three_boxes_are_refused_before_any_call(self):
        code, _stdout, stderr, calls, boxes_root = self.fanout("three", "set", BOXES[:3])
        self.assertNotEqual(code, 0)
        self.assertIn("3 boxes", stderr)
        self.assertEqual(calls, [])
        self.assertFalse(boxes_root.exists())

    def test_every_box_gets_the_set_of_its_rank(self):
        for count in (2, 4, 8):
            with self.subTest(boxes=count):
                boxes = BOXES[:count]
                # The target is a relative path, so the one --out of all boxes is a different folder in each box's folder.
                code, stdout, stderr, calls, boxes_root = self.fanout(f"run-{count}", "set", boxes)
                self.assertEqual(code, 0, stderr)
                self.assertEqual(stdout, "")
                # the recorded calls are the printed commands, in the same order
                print_code, printed, print_err, print_calls, _root = self.fanout(f"print-{count}", "set", boxes, print_only=True)
                self.assertEqual(print_code, 0, print_err)
                self.assertEqual(print_calls, [])
                self.assertEqual([["ssh", *call] for call in calls], printed_commands(printed))
                self.assertEqual(len(calls), 2 * count)
                for call in calls:
                    self.assertEqual(call[:2], NO_PROMPT)
                    for word in call:
                        # the tool reaches a box only on standard input, never as a path of the starting machine
                        self.assertNotIn(str(REPO), word)
                        self.assertNotIn("build_rank_local", word)
                for rank, box in enumerate(boxes):
                    directory = boxes_root / box / "set"
                    manifest = json.loads((directory / MANIFEST).read_text())
                    self.assertEqual((manifest["rank"], manifest["rank_count"]), (rank, count))
                    check_code, _out, check_err = run_tool("check", "--dir", directory, "--source", self.source)
                    self.assertEqual(check_code, 0, check_err)
                    self.assertEqual(sorted(p.name for p in (boxes_root / box).iterdir()), ["set"])

    def test_a_folder_name_with_a_space_arrives_as_one_folder(self):
        boxes = BOXES[:2]
        code, _stdout, stderr, _calls, boxes_root = self.fanout("space", "rank set; touch injected", boxes)
        self.assertEqual(code, 0, stderr)
        for rank, box in enumerate(boxes):
            self.assertEqual(sorted(p.name for p in (boxes_root / box).iterdir()), ["rank set; touch injected"])
            manifest = json.loads((boxes_root / box / "rank set; touch injected" / MANIFEST).read_text())
            self.assertEqual(manifest["rank"], rank)

    def test_a_failed_box_ends_the_run(self):
        boxes = BOXES[:4]
        code, _stdout, stderr, calls, boxes_root = self.fanout("fail", "set", boxes, fail_box=boxes[1])
        self.assertNotEqual(code, 0)
        refusal = [line for line in stderr.splitlines() if "fanout refused" in line]
        self.assertEqual(len(refusal), 1, stderr)
        self.assertIn(f"box {boxes[1]} ", refusal[0])
        self.assertIn("rank 1 of 4", refusal[0])
        # box 0: build and check; box 1: the build that failed; no later box
        self.assertEqual([call[2] for call in calls], [boxes[0], boxes[0], boxes[1]])
        self.assertEqual([call[5] for call in calls], ["build", "check", "build"])
        self.assertEqual(sorted(p.name for p in boxes_root.iterdir()), [boxes[0]])
        check_code, _out, check_err = run_tool("check", "--dir", boxes_root / boxes[0] / "set", "--source", self.source)
        self.assertEqual(check_code, 0, check_err)  # the set of the box before the failed one stays

    def test_a_box_that_already_holds_the_folder_ends_the_run(self):
        # The second box already holds a folder at the target: its build refuses, as on a run that is started again.
        boxes = BOXES[:2]
        root = self.tmp / "again"
        (root / "boxes" / boxes[1] / "set").mkdir(parents=True)
        code, _stdout, stderr, calls, _root = self.fanout("again", "set", boxes)
        self.assertNotEqual(code, 0)
        self.assertIn(f"box {boxes[1]} ", stderr)
        self.assertEqual(len(calls), 3)


if __name__ == "__main__":
    unittest.main()

"""Exercise the author policy with real Git hooks in isolated repositories."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest


CHECK = Path(__file__).resolve().with_name("check_commit_authors.py")


class CommitAuthorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.env = {
            "PATH": os.environ["PATH"], "HOME": temp.name,
            "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
        }
        self.git("init", "--initial-branch=main")
        self.git("config", "user.name", "Alex Example")
        self.git("config", "user.email", "alex@example.invalid")
        self.git("commit", "--allow-empty", "-m", "Initial commit")
        self.git("checkout", "-b", "feature")
        for event in ("commit-msg", "pre-push"):
            hook = self.root / ".git/hooks" / event
            hook.parent.mkdir(exist_ok=True)
            command = shlex.join([sys.executable, str(CHECK), "--trusted-main", "main", event])
            hook.write_text(f'#!/bin/sh\nexec {command} "$@"\n')
            hook.chmod(0o755)

    def git(self, *args, rejected=None):
        result = subprocess.run(["git", *args], cwd=self.root, env=self.env, text=True,
                                capture_output=True, timeout=15)
        if rejected:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(rejected, result.stderr)
        else:
            self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.strip()

    def test_agent_as_primary_author_or_committer(self):
        self.git("commit", "--allow-empty", "--author=Codex <agent@example.invalid>", "-m", "Change",
                 rejected="AI author or committer")
        self.env["GIT_COMMITTER_NAME"] = "GitHub Copilot"
        self.git("commit", "--allow-empty", "-m", "Change", rejected="AI author or committer")

    def test_squash_trailers(self):
        for trailer in ("Co-authored-by: Codex <agent@example.invalid>",
                        "  cO-AuThOrEd-BY: Claude Code <agent@example.invalid>",
                        "Co-authored-by: Assistant <copilot@example.invalid>"):
            with self.subTest(trailer=trailer):
                self.git("commit", "--allow-empty", "-m", "Update (#20)", "-m", trailer, rejected="AI co-authorship")

    def test_only_known_human_coauthors_and_unrestricted_prose(self):
        self.git("commit", "--allow-empty", "--author=Sam Example <sam@example.invalid>",
                 "-m", "Mention Codex and Copilot in documentation",
                 "-m", "Co-authored-by: Alex Example <alex@example.invalid>")
        self.git("commit", "--allow-empty", "--author=Claude Martin <claude@example.invalid>", "-m", "Example")
        self.git("commit", "--allow-empty", "--author=Devin Smith <devin@example.invalid>", "-m", "Example")
        self.git("commit", "--allow-empty", "-m", "Change", "-m", "Co-authored-by: Sam Example <sam@example.invalid>",
                 rejected="co-author must match")

    def test_pull_request_metadata_for_squash(self):
        event = self.root / "event.json"
        self.env.update(GITHUB_EVENT_NAME="pull_request", GITHUB_EVENT_PATH=str(event))
        pr = {"user": {"login": "alex"}, "title": "Explain Codex", "body": None}
        for body in (None, "Description\n\nCo-authored-by: Codex <agent@example.invalid>"):
            event.write_text(json.dumps({"pull_request": {**pr, "body": body}}))
            result = subprocess.run([sys.executable, "-I", str(CHECK), "--trusted-main", "main", "ci", "HEAD"],
                                    cwd=self.root, env=self.env, text=True, capture_output=True, timeout=15)
            self.assertEqual(result.returncode, int(bool(body)), result.stderr)
            if body:
                self.assertIn("Pull request: AI co-authorship", result.stderr)

    def test_push_rejects_bad_ancestor_below_clean_tip(self):
        self.git("init", "--bare", "remote.git")
        self.git("push", "remote.git", "main")
        self.git("commit", "--allow-empty", "--no-verify", "-m", "Update", "-m",
                 "Co-authored-by: Codex <agent@example.invalid>")
        bad = self.git("rev-parse", "HEAD")
        self.git("commit", "--allow-empty", "-m", "Clean tip")
        self.git("push", "remote.git", "feature", rejected=bad[:12])
        self.assertEqual(self.git("ls-remote", "remote.git", "refs/heads/feature"), "")


if __name__ == "__main__":
    unittest.main()

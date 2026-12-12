#!/usr/bin/env python3
"""Check raw Git identities and attribution in commit messages, locally and in CI."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unicodedata


TRAILER = re.compile(r"^\s*co[-_ ]?authored[-_ ]?by\s*[:=]\s*(.*)$", re.I)
AGENT = re.compile(
    r"\b(?:codex|chatgpt|openai|anthropic|copilot|gemini|cursor(?:agent)?|windsurf|"
    r"claude[-_ ]?code|aider|opencode|codeium|codewhisperer|tabnine|deepseek|"
    r"grok|qwen|openhands|amazon[-_ ]?q|augmentcode|replit[-_ ]?agent|"
    r"ai[-_ ]?(?:agent|assistant|bot)|gpt[-_ ]?\d+)\b|\[bot\].*\bai\b|"
    r"^(?:claude|devin|junie|kiro|mistral)(?:$|\s*<|\s+\d|[-_ \[]?(?:bot|ai|opus|sonnet|haiku)\b)|"
    r"(?:^|[<+@])(?:claude|devin|junie|kiro|mistral)(?:\.ai\b|\[bot\])",
    re.I,
)


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args], timeout=30).decode("utf-8", "replace")


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def check(source, identities, message, known_authors):
    for identity in identities:
        if AGENT.search(normalize(identity)):
            raise SystemExit(f"{source}: AI author or committer is not allowed.")
    for line in message.splitlines():
        trailer = TRAILER.match(unicodedata.normalize("NFKC", line))
        if trailer:
            identity = normalize(trailer[1])
            if AGENT.search(identity):
                raise SystemExit(f"{source}: AI co-authorship is not allowed.")
            if known_authors is not None and identity not in known_authors:
                raise SystemExit(f"{source}: co-author must match a human author already on main.")


def check_history(tips, known_authors):
    # Check every reachable commit, including merges, new branches and rewritten history.
    if not tips:
        return
    if git("rev-parse", "--is-shallow-repository").strip() != "false":
        raise SystemExit("Full history is required to verify commit authors.")
    records = git("log", "-z", "--no-show-signature", "--format=%H%x00%an <%ae>%x00%cn <%ce>%x00%B",
                  *sorted(tips), "--").split("\0")
    if records.pop() != "" or not records or len(records) % 4:
        raise SystemExit("Could not read commit metadata.")
    for index in range(0, len(records), 4):
        sha, author, committer, message = records[index:index + 4]
        check(sha[:12], (author, committer), message, known_authors)
    print(f"Verified {len(records) // 4} commits.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trusted-main", help="Use authors on this trusted ref to validate human co-authors.")
    parser.add_argument("mode", choices=["commit-msg", "pre-push", "history", "ci"])
    parser.add_argument("args", nargs="*")
    options = parser.parse_args()
    known = None
    if options.trusted_main:
        known = {normalize(line) for line in git("log", "--no-show-signature", "--format=%an <%ae>",
                                                 options.trusted_main, "--").splitlines()}
    if options.mode == "commit-msg":
        identities = [git("var", "GIT_" + role + "_IDENT").rsplit(" ", 2)[0] for role in ("AUTHOR", "COMMITTER")]
        check("Commit", identities, Path(options.args[0]).read_text(errors="replace"), known)
    elif options.mode == "pre-push":
        tips = set()
        for line in sys.stdin:
            _, sha, _, _ = line.split()
            if sha.strip("0"):
                tips.add(sha)
        check_history(tips, known)
    else:
        if options.mode == "ci" and os.environ.get("GITHUB_EVENT_NAME") == "pull_request":
            pr = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())["pull_request"]
            check("Pull request", [pr["user"]["login"]], pr["title"] + "\n" + (pr["body"] or ""), known)
        check_history(set(options.args or ["HEAD"]), known)


if __name__ == "__main__":
    main()

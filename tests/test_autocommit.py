import subprocess

from devagent.sandbox.local import commit_worktree, create_worktree, current_branch, is_merged, merge_branch


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout


def test_commit_worktree_commits_changes_but_not_notes(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "a.py").write_text("x = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    wt, branch = create_worktree(repo, "r_test")

    assert commit_worktree(wt, "nothing") is None  # clean tree: no empty commit

    (wt / "a.py").write_text("x = 2\n")
    (wt / "NOTES.md").write_text("scratch\n")
    sha = commit_worktree(wt, "devagent: fix")
    assert sha
    assert "a.py" in _git(repo, "diff", "--stat", f"main...{branch}")
    assert "NOTES.md" not in _git(repo, "show", "--stat", "--format=", branch)


def test_merge_branch_after_commit(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "t")
    _git(repo, "config", "user.email", "t@t")
    (repo / "a.py").write_text("x = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "init")
    wt, branch = create_worktree(repo, "r_m")
    assert is_merged(repo, branch)  # no commits yet: nothing to merge

    (wt / "a.py").write_text("x = 2\n")
    commit_worktree(wt, "fix")
    assert not is_merged(repo, branch)
    assert current_branch(repo) == "main"

    ok, _ = merge_branch(repo, branch)
    assert ok and is_merged(repo, branch)
    assert (repo / "a.py").read_text().strip() == "x = 2"

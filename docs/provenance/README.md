# Commit provenance

Every generated artifact records the commit it was made from (`git_commit`, and fields such as `run_git_commit`, `export_git_commit`, `soak_git_commit` or `fresh_git_commit`). On 2026-12-03, before the repository was first published, the author and committer e-mail of all 103 commits was rewritten to a GitHub no-reply address. Nothing else changed: each rewritten commit has the same files (tree), dates, name and message as the original. But a commit's ID depends on its author, so every commit received a new ID.

Committed evidence was not edited, so it still records the original IDs, as do commit messages and documents that quote a commit (for example "generated at 8c8e762"). [`commit-map.tsv`](commit-map.tsv) maps each original ID to its new one, in history order:

```bash
grep ^8c8e762 docs/provenance/commit-map.tsv     # original ID (or a prefix) -> new ID
git show --stat <new ID>
```

`tests/test_commit_provenance.py` checks that every commit ID recorded in `artifacts/` is either in this map or in the history, and that every mapped commit exists.

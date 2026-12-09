# Beads: stanli work tracker

stanli tracks work items in beads (`bd`). The issue database is public:
`bd dolt push` sends it to `refs/dolt/data` on github.com/seantalts/stanli.
Write every issue, note and memory as if it were a public GitHub comment.
Never put in it code or data that users sent privately, credentials, or
personal details.

Setup in a fresh clone: `bd bootstrap`. Worktrees use the main clone's
database. From outside the repo, use `bd -C <path-to-clone> <cmd>`.

GitHub issues stay the place for user reports and discussion. Beads holds
the work: what is open, in progress, blocked and done, with the notes that
explain it.

- At the start, run `bd ready` and `bd list --status=in_progress`.
- Before a non-trivial piece of work, find its issue or create one:
  `bd create --title="..." --description="..." --type=task|bug|feature --priority=0-4`
  Put the GitHub issue or PR number in the title (e.g. `gh#657`).
- Claim it with `bd update <id> --claim`. Record progress with
  `bd update <id> --append-notes="..."`: branch, findings, next step. Use branch
  names, not local paths.
- Link blockers with `bd dep add <issue> <depends-on>`.
- Close finished work with `bd close <id> --reason="..."`.
- Run `bd dolt push` after closing work or at the end of a session.
- Durable project knowledge goes in `bd remember "..." --key <slug>`.

Subagents do not get this text. When you delegate work, put the issue id
and the `bd` commands to run in the brief.

Never run `bd edit` (it opens an editor).

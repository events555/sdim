# Branch record of events555/sdim (steps R4 and R6)

The owner asked for this: "once everything is done remove and consolidate redundant branches before
starting your new tasks, always have readable and meaningful branch names". You only write the record.
You delete nothing, rename nothing and push only to the planning branch
`claude/sdim-xtim-improvements-2oaee7`, with `[skip ci]` in the message.

1. **R4.** Write every branch of `git ls-remote --heads` to `plans/status/branches.tsv`: name, full tip SHA,
   date and author of the tip, every author of commits that are not in `main`, count of those commits, and
   one state. The states are `in main` (the tip is an ancestor), `same changes` (`git cherry` shows nothing
   new), `own work`, or `protected`. Check that the count equals `git ls-remote`.
   Protected: `main`, `quality`, `dev`, `shepherd`, `claude/pyo3-tableau-rust-port-XNBSO`, every branch with
   `dependabot` in its name, the planning branch, `upgrades-2.1`, and any branch with a commit by someone
   other than Sohan100 that is not in `main`, except those whose content is in `main` in a clean copy
   (`parity-columns`, replaced by `parity-columns-2`), which you list for the planner.
2. **R6.** For each branch with own work, read its commits and its diff to `main`, and give one verdict with a
   reason in a line. `folded` means that its content is in `main` or in the list of commits that section 5 of
   `plans/next-version.md` folds into `upgrades-2.1`, and you name the commit that holds it. `keep` means
   that it holds work we still need, with a readable new name. `obsolete` means that later work replaced it,
   and you name that work. In doubt it is `keep`.
3. Commit after each step as Sohan100, author and committer:
   `git -c user.name=Sohan100 -c user.email=57604769+Sohan100@users.noreply.github.com commit`. No co-author
   line, no session link, no tool or model name. Use `git add -f plans`, fetch and merge first, and
   never force push. Never push to `main`.

Report to the planner session with `send_message` after each step: the counts per state, the branches you
were unsure about, and anything you could not check. The planner approves the list before anyone deletes.

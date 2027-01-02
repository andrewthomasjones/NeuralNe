# AGENTS.md: how we work on NeuralNe

NeuralNe estimates effective population size (Ne) from genepop files by neural posterior estimation: an R package at the repository root that wraps the Python package in `python/`.

Standing rules for anyone working on this repository: people, Claude Code and its subagents.
Changing a rule here is a strategic decision: ask Andrew first and log the answer in `decisions.md`.
Each rule lives only here; agent specs and other files point to these sections.

**Two repositories.** This public repository holds the code, this file, the README and the CI
workflows. The maintainer's process files (`plan.md`, `decisions.md`, `TODO.md`, `.claude/`,
`dev/`, `literature/`) are kept in a private companion repository that shares the maintainer's
working folder; they are never committed here (`dev/hooks/HOOKS.md`, "Two repositories").
The paper is a public repository of its own, `NeuralNe-Paper-I`, and a submodule here in `paper/`.
Outside contributors need only §3 and `CONTRIBUTING.md`; the rest describes how the
maintainer and their agents work.

## 1. Repository documents

| File | Holds | Updated by |
|---|---|---|
| `AGENTS.md` | these rules | rarely; changes need Andrew's OK |
| `plan.md` | **the single source of truth** for scope, design, phases, known bugs and open questions | the PR that does the work |
| `decisions.md` | the decisions log: every strategic decision, `D-NN` | the PR that makes or carries out the decision |
| `TODO.md` | the job queue: `T-NN`, plan link, estimate, needs, blocked, branch/PR, status | the PR that does the work (its only owner) |
| the main checkout's `.cache/inbox.jsonl` (not tracked) | the request inbox: every message from Andrew, `I-NN`, until resolved (§2) | `dev/hooks/inbox.sh` (hooks log; Claude resolves) |
| `paper/references.bib` | the one bibliography, for the paper and the packages; lists every file held in `literature/` | straight on the paper repository's `main` (§7) |
| `dev/reviews/` | review reports | the session that ran the review |

**TODO.md is kept chronological where possible**: the Queue lists jobs in the order they will be
done (a job after the jobs it needs, then by Andrew's priorities), and Done lists jobs in the
order they finished, newest last. A new job goes where Andrew puts it, else where it can first
start (review findings: §6). Only Andrew changes priorities.

**Timestamps** in these documents (TODO.md's "Last updated" and Done rows, decisions, inbox
entries, report headings) are `YYYY-MM-DD HH:MM` in local time, UTC+10, with no zone
printed. Get it with `TZ=Etc/GMT-10 date '+%Y-%m-%d %H:%M'`; never guess it. File names use the date only (`full-review-2026-01-31.md`).
**References** in TODO.md and plan.md name files and functions, not line numbers, which go stale.

**Naming**: one ID scheme everywhere, never mixed with ad-hoc labels:

| Thing | ID | Lives in | Example |
|---|---|---|---|
| job | `T-NN` | TODO.md | `T-07` |
| decision | `D-NN` | decisions.md | `D-12` |
| phase | `Phase N` (sub-phases `Phase Na`) | plan.md §E | `Phase 3`, `Phase 6a` |
| cross-cutting stream | `Stream X` (items `X1`, `X2`, ...) | plan.md §E | `Stream M`, `M4` |
| known bug | `#N`, written "bug #N" | plan.md §F | `bug #3` |
| inbox request | `I-NN` | `.cache/inbox.jsonl` | `I-04` |

Numbers are zero-padded to two digits (three once past 99), assigned in order, and never reused or
renumbered, except to resolve a clash when two branches took the same number (§4.5). Review
findings, inbox requests and follow-ups all become `T-` jobs; reports refer to them by that ID.

Read `AGENTS.md`, `plan.md`, `decisions.md` and `TODO.md` before starting work. They win over
anything else (conversations, memory notes, issues), and `plan.md` and `decisions.md` win over
`TODO.md`; raise any conflict with Andrew rather than silently picking one. When resuming, deal
with open inbox requests (`dev/hooks/inbox.sh list`).

## 2. Principles

- **Ask before strategic choices**: layout, environment pinning, licence, credentials and secrets,
  third-party services, publishing anything outside this repo (packages, datasets, releases, posts),
  dropping methods or features, public API names, merge policy, repo visibility. Give a
  recommendation, ask, and record the answer in `decisions.md`. Tactical choices inside an agreed
  job don't need asking; name them in the PR summary.
- **Literature first.** A methodological question (how to simulate, filter, estimate, test or
  compare something) starts with how published work does it, before a method of our own is designed
  or tried. Use a published method that fits, common practice above all. Where several fit, compare
  them on our own cases, and tell Andrew how widely each is used: one paper is not common practice.
  A method of our own is used only where no published one fits, or tests show that ours does better,
  and only with Andrew's OK. Reading and citing: §7.
- **Settled decisions stay settled.** Don't reopen a `D-NN` without new information; if a change
  would contradict one, say so and ask.
- **If something isn't where expected, say so and stop.** Don't widen the search (especially
  outside the repo); ask.
- **Keep Andrew informed** with short updates at each step: what was done, what's next, what failed.
- **Keep going while questions are open**: pick up queued work that doesn't depend on the answer.
- **Three attempts, then escalate.** After two failed attempts at the same problem, hand the third
  to a Fable subagent with what was tried and the evidence. If that fails too, stop and ask
  Andrew.
- **Every request is dealt with.** A hook logs each message from Andrew, mid-task ones
  included, as an inbox entry `I-NN`. Before ending a turn, resolve each:
  `dev/hooks/inbox.sh resolve I-NN <how> "note"`, where `<how>` is `done`, `queued:T-NN` (a TODO.md
  row added at once), `declined` (with the reason given to Andrew) or `no-action` (an answer, an
  approval); `waiting` marks one still in hand across turns. A hook blocks ending the turn while
  this session has an open entry.
- **Work inside this folder.** Write, create and delete only inside the project folder, unless
  `decisions.md` records a standing exception from Andrew. Reading outside it is fine (never
  credentials). A task that can't avoid writing outside (a global config, another repo) waits for
  Andrew's explicit OK, every time, naming the path. Scratch goes in
  `.cache/<agent-or-task>-scratch/` (gitignored), never `/tmp` or a session scratchpad; nothing is
  installed globally. Package managers' own caches are fine where they keep them.
- **Never the whole machine.** Local compute uses at most 4 cores in all (workers, `make -j`,
  BLAS and OpenMP threads, jobs running at once) unless Andrew or
  `decisions.md` says otherwise.
- **Simple, easy-to-edit code**: small single-purpose functions, one implementation of each
  concept, no clever tricks where a plain version is fast enough. Delete dead and commented-out code
  rather than keeping it. Regular simplification passes (at least one at the end of each phase).
- **Nothing personal in the public repository**: no process files, notes, real data or anything from
  the research repository the Python code is copied from beyond the code itself.
- **AI-written public text is flagged** until a person has checked it: `#FIXME_AI` above roxygen
  blocks (§3) and Python docstrings, and a visible "AI-written draft, awaiting review" note on
  README examples, vignettes and documentation pages.

## 3. Language rules

### All code

- **Comments explain why, not what.** Names say what code does; comments give the reason, the
  source and the trap: a non-obvious constraint, a workaround, index conventions (0- vs 1-based,
  column layouts), numerical safeguards. Maths cites the paper equation (e.g. `# Author YYYY eq. N`).
  Delete comments that only restate the code.
- **User-facing documentation and messages** carry no `T-`, `D-` or review IDs, and no pictographic
  emoji (ticks and similar symbols are fine).
- **Consistent names and layout.** Files, functions, classes and constants each follow one naming
  convention, the language's usual one unless `decisions.md` records another, and each file holds
  one concern, named for it. Brownfield code is brought into line as soon as practical, once tests
  cover it: renames and moves between files go in their own behaviour-preserving PRs. A name used
  from outside the project (an exported function, a CLI option) keeps a deprecated alias for one
  release; only the alias line may suppress the naming lint.
- **Logging.** Significant actions (data loaded, run started/finished, files written) are logged at
  INFO as they happen, one line each; fallbacks and skipped work at WARNING.
- **Tests first.** Every bug fix lands with a regression test that would have caught it, in the
  same commit. A known but unfixed bug gets a correct-value test marked skipped with the bug and
  the fixing job (`skip("bug #N, T-NN")`), removed by the PR that fixes it. A test must fail when
  the behaviour it covers is broken: it asserts values, not just that the code runs.
- **Flaky tests are fixed, never skipped, retried or slowed down to pass.** If the cause can't be
  found, delete the test, say why in the PR, and queue a job to replace it.
- **Real behaviour over mocks**: real data samples, real dependencies, temp dirs. Tests never
  write to the project's real data or results stores.
- **GUIs are checked by looking.** A change to anything with a GUI is run and looked at
  (screenshot or browser) before it's called done; the test plan says what was viewed.
- **Coverage** target 95 %. The floor in `.github/coverage-baseline.txt` (R) and
  `.github/coverage-baseline-python.txt` (Python) only goes up,
  as far as the target (the file's second line): CI fails below the floor, and when coverage is
  over 2 points above it, CI says so and the PR raises the floor to 1 point below the measured value.
- **Brownfield code gets the ratchet first.** The PR that adopts the template measures the existing
  code's coverage, commits it as the floor and turns the CI ratchet on, before any change to
  behaviour.
- **Pin numbers before refactoring code that computes results** (estimates, metrics, scores):
  `main` must already have tests pinning its outputs at fixed inputs; the PR keeps them passing or
  explains each changed value. Pinned inputs use distinct, mixed-sign values so that a reordering
  changes the result.
- **Speed.** For speed-critical code, benchmarks and their committed baseline results live in
  `dev/bench/`; no unexplained slowdown over about 10 % against that baseline. A benchmark a
  decision cites keeps its script and results there.
- **Runnable docs stay runnable.** Commands and snippets in README.md and here are re-run when the
  code they show changes, and are checked in CI where practical.

### Python (`python/`)

- **uv** manages the environment: `uv sync`, `uv run --frozen ...`. No `uvx`, no `uv tool install`,
  no global pip.
- **ruff** check and format; fix findings rather than suppressing them.
- **Docstrings**: Google style on every function and method, private ones included (ruff's `D`
  rules skip those, so pr-reviewer checks them): summary, then `Args:` / `Returns:` / `Raises:`.
  Typer/Click commands document parameters with `help=` instead.
- **Type hints** on every function signature.
- **Logging** with stdlib `logging` (module-level `logger = logging.getLogger(__name__)`), never `print`
  in library code.
- **Tests**: pytest, files named by what they cover (`tests/test_<module>.py`); slow tests marked
  `@pytest.mark.slow` and run weekly.
- **Notebooks** are committed with outputs stripped (nbstripout), except where outputs are the record.
- **Dependencies**: runtime code imports only the stdlib and `[project].dependencies`; dev tools
  (pytest, ruff, notebooks) live in a dev dependency group.

### R package

- Follow [R Packages (2e)](https://r-pkgs.org/), the
  [CRAN submission checklist](https://cran.r-project.org/web/packages/submission_checklist.html)
  and [policies](https://cran.r-project.org/web/packages/policies.html): `R CMD check --as-cran`
  gives 0 errors, 0 warnings and no notes (bar "New submission" before a first release). CI runs
  it only for a PR that changes more than `R/` code and tests or is labelled `full-check`, and
  weekly; other PRs get the tests and a code-against-docs check. Label a PR that changes what
  examples run or which packages the code calls, and the last one before a release.
- A **personal** package (not for CRAN; `decisions.md` says which) meets the same standards where
  possible, without the submission items: `cran-comments.md`, `NEWS.md`, win-builder, R-hub.
- **`README.md` is generated from `README.Rmd`** with `devtools::build_readme()`; both are committed,
  and CI's `check-readme.R` fails when they disagree.
- usethis/devtools workflows; testthat 3rd edition; roxygen2 with markdown.
- **`#FIXME_AI`**: any roxygen block (`#'`) written by an AI gets a plain `#FIXME_AI` line directly
  above it, and its description starts with "**AI-written draft, awaiting review.**" so that users
  see it too (Python: `# FIXME_AI` above the definition, the same sentence in the docstring). A
  human removes both after checking the text; `.github/scripts/check-ai-flags.py` fails when only
  one is there. All tags must be gone before CRAN
  submission. `.lintr` exempts this tag; plain `TODO`/`FIXME` comments are still flagged.
- **`cli` for all user-facing messages**: a `verbose` argument backed by
  `getOption("NeuralNe.verbose")`, `cli_progress_step`/`cli_progress_bar`, `cli_alert_*`, and
  `cli_abort`/`cli_warn` with inline markup, `call`, and classed `NeuralNe_error_*` conditions.
  Message output is tested with `expect_snapshot()`.
- Minimal Imports (`pkg::fun` or `@importFrom`); no writing outside `tempdir()`; no `set.seed`,
  `print` or `cat` side effects; functions that change `options()`, `par()` or the working
  directory restore them (`on.exit()` or withr).
- Every exported function documents `@return` and has runnable `@examples` under 5 s; slow ones go
  in `\donttest{}`, never `\dontrun{}`.
- Slow tests call `skip_on_cran()`.
- **`NEWS.md` is never touched except when releasing to CRAN**; then it gets a line for every
  user-facing change, and the version is bumped at release.
- Before a CRAN submission: win-builder (devel and release) and R-hub checks are clean, and
  `cran-comments.md` is current. R-hub runs many platforms on
  this repo's Actions: run it only then.
- **renv**: CI installs the latest CRAN versions; `renv.lock` is kept updated to match.
- `lintr::lint_package()` clean.
- Test-only or private data never ships: keep it out of the build (`.Rbuildignore`) and guard its
  tests with a `skip_if_not(...)` helper; coverage gates must be met by synthetic fixtures alone.
- Compiled code (Rcpp/TMB): comment index conventions at every R/C++ boundary.

### Research, data and analysis (any language, or none)

- **Every run is tracked**: experiments, simulations and analyses run from committed code and
  committed configs, never an untracked scratch script, and each result records the commit SHA,
  config and seed it came from. Results from uncommitted code are drafts and are never written over
  tracked results.
- **Raw data** is read-only. Where it lives (tracked in the private companion repo, or git-ignored and
  fetched) is a decision in `decisions.md`; either way `data/README.md` records its provenance
  (source, version, date, licence) and how to get it.
- **Numbers in the docs agree with their source files**; when a result changes, grep for its old value.
- **Mathematical claims** (derivations, estimators, published formulas the code relies on) get a
  `maths-reviewer` check (§6), and the papers they come from are in `literature/`.

## 4. Ways of working

1. **Never commit or push to `main`** (except the paper's, for `references.bib` alone: §7). Git
   hooks in `dev/hooks/` guard it locally (why: D-05; how: `dev/hooks/HOOKS.md`), and a Claude Code
   hook blocks skipping them. `tidy.sh` sets `core.hooksPath` when unset; changing it is for a person.
2. **Andrew works in the main checkout on `main`.** Agents work in one git worktree per job
   (under `.claude/worktrees/` or `.cache/wt-<job>/`), never moving the main checkout's HEAD. Anything
   on an unmerged branch isn't there for Andrew yet: say so, or give commands that work from `main`.
   Git-ignored state (secrets, untracked data, `literature/` PDFs, caches, results stores) and the
   paper (`paper/`) live in the main checkout only; worktrees read it from there and never copy secrets. A new worktree first
   runs §8's setup command (`renv::restore()`, `uv sync`); if that fails, stop rather than install
   anything outside the project. A worktree is removed once its branch is merged (item 11).
3. **One TODO job per branch**, from an up-to-date `main`, named by the kind of work:
   `feature/<name>` for new behaviour, `fix/<name>` for a bug, `chore/<name>` for upkeep that
   changes no behaviour and
   `docs/<name>` for documentation only (a naming convention, not a gate; `tidy.sh` counts
   `feature/` and `fix/` merges towards the full-review cadence). A job split over several PRs may keep its first prefix. A PR that only records decisions
   needs no job. The branch's first commit sets the job's
   Status and Branch in `TODO.md`. A branch may be cut from another
   open PR (a stacked branch) only when its job needs that work: its PR says so, the base PR
   merges first, and `main` is merged in before the merge.
4. **Small, logically scoped commits.** Commit regularly; push once per round of work, not per
   commit: each push to an open PR starts a CI run, and a superseded run holds a runner until cancelled.
5. **Open the PR with `gh pr create`**, as a draft (`--draft`) while more pushes are coming: CI
   skips drafts, and `gh pr ready` runs it once. The title says what changed,
   e.g. `Fix NaN handling`, with no `T-` or `D-` IDs; `TODO.md` links each job to its PR. The body uses the
   template's two sections: `## Summary` (what and why, tactical choices) and `## Test plan` (a
   checklist of what was actually run). It says nothing about queue changes: the queue is private.
   The same PR updates `TODO.md`, `plan.md` and `decisions.md` to match the change (the pre-push hook refuses a
   code branch that TODO.md doesn't name; the process files are committed with `dev/private.sh`). If `main` moved meanwhile, merge it into the branch and
   renumber any clashing `T-`/`D-` IDs.
6. **CI**: `gh pr checks --watch`. Steps CI skips count as green, and so does a PR with no checks
   once `gh pr diff <n> --name-only` shows only docs (a code PR also shows none just after a push);
   before CI exists, report the local checks from the test plan.
7. **Every PR is reviewed, no exceptions**, by the `pr-reviewer` agent. Post its findings, and what
   was done about each, as a PR comment (the post-merge hook checks one exists). Fix every
   high-severity finding; fix the others or explain why not. Check that a finding is real before
   acting on it: reviewers are sometimes wrong. Use the code-review and security-review skills on
   non-trivial changes too. **A PR never weakens its own checks** without Andrew's OK: lowering
   the coverage floor; deleting, skipping or loosening tests; relaxing lint, CI or hook rules; or
   editing the agent specs and settings that enforce them. Its summary says so, and it waits for the OK whatever item 9 says.
   **Private changes are reviewed too**: the private repository has no PRs, so each review also covers
   its hooks, agent specs, settings and sync tool since the last one (its tag `reviewed`, moved once the
   findings are dealt with; they are reported to Andrew, not in the public PR).
   **Citations are flagged for Andrew**: a PR that adds or changes one, anywhere, gets a comment headed
   "Citations for review": the output of `dev/hooks/citations.py table <worktree>`, which gives the full
   reference, where and for what it is cited, and what was read (§7), for every citation in each passage
   the PR touches. Add by hand any citation the script misses, and any source a passage relies on without
   citing it.
   Work without a PR lists them in the message to Andrew.
   **A PR that adds a citation, or changes code under one, also gets a `maths-reviewer` run**, with the
   five questions in its spec for each citation. Its findings are dealt with and posted like the
   `pr-reviewer`'s. In a PR it has already reviewed, a later change to a citation's wording alone goes
   back to the same reviewer as a follow-up question; in any other PR, a change to what a source is
   cited for gets a run.
   **A commit that changes only comments and docstrings** in a PR already reviewed needs no new
   `pr-reviewer` run, once `dev/hooks/same-code.py` shows that the code is the same.
8. **Big plan or design changes** get an independent review (a Fable subagent) before work starts.
9. **Merge with `gh pr merge --merge`** (merge commits only, D-02), as a command of its own. Every PR waits for Andrew's OK before it is merged.
10. **At most three open PRs.** At the cap, finish and merge before opening another.
11. **After a merge**: post a queue update (the `queue-update` skill), check whether the merged branch got
    further commits after the merge (if so they need their own PR), stop your own background
    tasks and subagents whose work is done (`tidy.sh` can't see them), and deal with any finished
    worktree that `tidy.sh` reports: it removes the others itself.
12. **Parallel work**: independent tasks touching disjoint files may run as parallel subagents in
    separate worktrees.
13. **Open issues**: `tidy.sh` lists those no `TODO.md` job names, at each session start and after
    each merge. Look into each the same day, then close it with a comment saying what fixed it, or
    queue a job that names it ("issue #N"). Replies to other people's issues wait for Andrew's OK.

## 5. CI (GitHub Actions)

The repo is public, so Actions minutes are free, but runs are still kept short and few: they
are what a contributor waits for, and the habits carry to private projects. Workflows:

- PRs run **a job on Linux for each half**, side by side, with steps that run when that half
  changed; the full OS/version matrix and slow tests run weekly and on demand. What can run at the
  same time does: a PR waits only for the slowest part.
- **R with the real Python package** is a job of its own (`end-to-end.yml`): every test, every example
  and README.md's code, where the only tests that may be skipped are those not meant for the system.
  It runs on Linux for a PR that changes the code of either half, R's tests, the example data or
  README.md, or is labelled `end-to-end`, and on all three systems weekly and before a release.
- **The website** (pkgdown, with the Python package's pages under `python/`) is built by `site.yml` for a
  PR that changes what is on it, and weekly. It is not published: that needs Andrew's yes.
- **R's and Python's help agree**: `docs-parity.py` fails when the description of an argument that both
  have changes in one only. Change the other too, or record the difference with `--accept`.
- A docs-only PR (Markdown, `literature/`, `.claude/`, `dev/reviews/`) runs no CI but the
  end-to-end job, for README.md, and the website build: the git hooks ran its checks. A docs-only push
  to a PR whose last push passed repeats no code steps (`.github/scripts/ci-changes.sh`).
- A push to `main` runs no CI, since the PR's run already tested the merge result (an R package's
  only refreshes the package cache); the weekly run checks `main`.
- `concurrency` cancels a PR's superseded runs only; runs on `main` are never cancelled.
- Every job has `timeout-minutes`.
- Caches are saved from `main` only, where the action allows it (10 GB limit), and added only when
  the CI-minutes review shows they save time.
- **Any workflow that uses caching has a scheduled uncached run** (weekly), so a stale cache can't
  hide a broken fresh install. A failing scheduled run opens an issue.
- **No macOS machine is no reason to wait.** GitHub often has none free, and cancels the job after 15
  minutes. If what it would run passed on a Mac of our own, on the same code
  (`.github/scripts/try-install.R` for a real install), a merge or release need not wait for it. The
  PR says that it was run locally. A job that ran and failed still counts.
- Coverage is reported in the job summary and on Codecov (flags `r` and `python`), which never
  blocks a PR: the committed floors do (§3). No other third-party services.
- The pre-push hook runs the fast local checks first (`check-docs.sh`, then the profile's
  `dev/hooks/verify-fast.sh`; under ~1 minute).
- Actions are pinned: GitHub's own by major version, third-party ones by commit SHA with the version
  in a comment; dependabot updates them monthly in one grouped PR.
- **CI-minutes review after the 3rd merged PR** (TODO `T-01`), and again every 15 merged PRs
  without a full review (`tidy.sh` says when): the `ci-minutes-review` skill.

## 6. Agents

Definitions in `.claude/agents/`. Hooks are plain scripts that remind or block; the development
session runs the agents.

| Agent | Model | When | Does |
|---|---|---|---|
| `pr-reviewer` | Sonnet | every PR, before merge, and again after big fixes | read-only review of the change |
| `full-review` | Fable | when `tidy.sh` says one is due, or on demand | whole-repo review: code, documents' consistency, progress, CI cost |
| `plan-auditor` | Fable | when a plan phase is finished | checks every plan item and decision is implemented, documented and working |
| `chores` | Sonnet | when `tidy.sh` or `check-docs.sh` flags something, or on demand | report-only: exact doc and bibliography edits for the next PR; leftovers |
| `maths-reviewer` | Fable (most capable) | every PR that adds a citation or changes code under one (§4.7); on demand: the whole project or one target | mathematical correctness of code and sources against the literature |
| `after-action-report` | Fable | when the project (or a major phase) is complete | learnings to feed back into the project template |

A review's findings become TODO jobs (with estimates) and plan/decision edits in a normal PR.
They go at the front of the Queue (after any jobs they need), except those ranked low, which go
where they can first start.
Reviews pause while the review backlog in TODO.md (jobs with `review` in Needs) is over ~5 h,
except those §4.7 requires on a PR.

## 7. Literature

- Papers and reference material live in `literature/` (git-ignored by default). The bibliography is
  `paper/references.bib`, shared with the paper: it lists every file held in a `file` field, with full
  reference details and the version in `held` (never `note`, which prints in the paper). Check it
  before searching for a paper.
- Every new file in `literature/` gets an entry with the PR that adds it (`dev/hooks/check-docs.sh`
  checks).
- **The paper is its author's.** Agents change only `references.bib` there, committed straight to that
  repository's `main`, and only when `paper/` holds no unsaved changes and no unpushed commits, since
  their push would publish those; otherwise they stop and ask. It is public, so its fields hold
  nothing private (steps: `dev/hooks/HOOKS.md`, "The paper").
- **A paper is read before it is cited**, and checked against what it is cited for; its details, its
  abstract or another paper's summary are not enough. It is saved in `literature/`, and its entry's
  `read` field says when it was read and what it was found to say, and `citedfor` what each file cites
  it for (`dev/hooks/citations.py check`, run by `check-docs.sh`). If a paper can't be got, ask Andrew, who will supply it.
- **Papers are read by a subagent**, which reports those two fields for each; the main session reads
  only the passages it relies on. This is a standing request from Andrew to use one.

## 8. Commands

```bash
Rscript -e 'renv::restore()'                 # restore the environment from renv.lock (also first, in every new worktree)
Rscript -e 'devtools::document()'            # roxygen -> man/, NAMESPACE
Rscript -e 'devtools::test()'                # tests
Rscript -e 'pkgload::load_all(attach_testthat = FALSE); lintr::lint_package()'  # lint
Rscript -e 'devtools::check()'               # R CMD check
Rscript -e 'covr::package_coverage()'        # coverage
.github/scripts/check-ai-flags.py            # AI-written documentation still to check (0 before release)
.github/scripts/docs-parity.py               # R's and Python's help agree (--accept records a difference)
.github/scripts/build-site.sh                # the website, in docs/ (needs pandoc and uv), about 1.5 minutes
(cd python && uv sync)                       # the Python environment (also first, in every new worktree)
(cd python && uv run --frozen ruff check . && uv run --frozen ruff format --check .)
(cd python && uv run --frozen pytest --cov)  # Python tests and coverage (faster: OMP_NUM_THREADS=1 and -n 4)
Rscript .github/scripts/end-to-end.R python/.venv/bin/python  # R with the real Python package, about 1.5 minutes
Rscript .github/scripts/without-python.R     # the tests and examples as on CRAN, where nothing may start Python
dev/hooks/check-docs.sh                      # living documents
dev/hooks/test-guard.sh                      # after editing anything in dev/hooks/ or .github/scripts/
dev/private.sh status                        # git for the private companion repo (process files)
```

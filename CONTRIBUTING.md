# Contributing to NeuralNe

> **AI-written draft, awaiting review.**

Thank you for helping. Bug reports, questions and pull requests are all welcome.

## Report a bug or ask a question

Open an [issue](https://github.com/andrewthomasjones/NeuralNe/issues/new/choose). For a bug, include
the code you ran, all of the message you got, and what `NeuralNe::neuralne_sitrep()` prints. If a
genepop file is needed to show the bug, try to make one with `simulate_pop()`. Issues are public, so
don't attach data that you can't share.

## Suggest a change

For anything larger than a small fix, open an issue first, so that we can agree on it before you
spend time on it. New statistical methods usually need to come with a published source.

## Make a change

NeuralNe is two packages in one repository: the R package at the root, and the Python package that
does the computing in `python/`. You only need to set up the half that you change.

1. Fork the repository, and make a branch from `main`.
2. Set up what you need, from the root of the repository. The R half is developed with R 4.6, though
   the package works with older ones. The Python half needs [uv](https://docs.astral.sh/uv/).

   ```bash
   Rscript -e 'renv::restore()'   # R, with the packages in renv.lock
   (cd python && uv sync)         # Python
   ```

3. Make the change, with a test. A bug fix needs one that fails without it.
4. Run the checks for the half that you changed:

   ```bash
   # R
   Rscript -e 'devtools::document()'
   Rscript -e 'devtools::test()'
   Rscript -e 'pkgload::load_all(attach_testthat = FALSE); lintr::lint_package()'

   # Python
   (cd python && uv run --frozen ruff check . && uv run --frozen ruff format --check .)
   (cd python && uv run --frozen pytest)
   ```

   If you changed how R and Python work together, run R's tests with the real Python package too:

   ```bash
   Rscript .github/scripts/end-to-end.R python/.venv/bin/python
   ```

   On Windows the path is `python/.venv/Scripts/python.exe`.

5. Open a pull request that says what changed and why. The automatic checks start once
   the maintainer approves them.

The language rules are in section 3 of [AGENTS.md](https://github.com/andrewthomasjones/NeuralNe/blob/main/AGENTS.md). The rest of that file is about how the
maintainer works, and names files that are not in this repository; you can ignore it.

## Work done with AI

You may use AI tools, but check what they write before you send it, and say in the pull request that
you used them.

## Licence

What you contribute is released under the package's licence, GPL (>= 3).

Everyone taking part is asked to follow the [code of conduct](CODE_OF_CONDUCT.md).

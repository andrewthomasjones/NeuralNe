<!-- Title: what changed, in a few words. -->
## Summary
<!-- What changed and why (bullets); choices made along the way. -->

## Test plan
<!-- A checklist of what was actually run, with results. -->
- [ ] `devtools::test()` and `lintr::lint_package()` (R changes)
- [ ] `uv run pytest` and `uv run ruff check` in `python/` (Python changes)
- [ ] R's tests with `neuralne` installed, if the change touches how R calls Python

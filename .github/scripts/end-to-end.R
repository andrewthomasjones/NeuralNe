# Run every test and example of the R package with the real Python package, and fail if a test is skipped
# for any reason but the system it runs on.
# Usage, from the root of the repository: Rscript .github/scripts/end-to-end.R path/to/python
# The path is used as given, since a link leads out of its environment.
python <- commandArgs(trailingOnly = TRUE)[1L]
stopifnot(file.exists(python))
if (!startsWith(python, "/") && !grepl("^[A-Za-z]:", python)) {
  python <- file.path(getwd(), python)
}
Sys.setenv(NOT_CRAN = "true", R_USER_CACHE_DIR = tempfile("cache-"))
options(NeuralNe.python = python)
pkgload::load_all(quiet = TRUE)

done <- testthat::test_local(reporter = "summary", load_package = "none", stop_on_failure = TRUE)
said <- unlist(lapply(done, function(test) {
  skips <- Filter(function(result) inherits(result, "expectation_skip"), test$results)
  return(sprintf("%s (%s)", rep(test$test, length(skips)), vapply(skips, conditionMessage, character(1L))))
}))
# What a test can't do on one system, skip_on_os() leaves out there. No other reason counts.
skipped <- grep("On (Windows|Mac|Linux)\\)$", said, value = TRUE, invert = TRUE)
if (length(skipped)) {
  stop("Skipped: ", toString(skipped))
}

for (page in list.files("man", "[.]Rd$", full.names = TRUE)) {
  message("Examples of ", basename(page))
  pkgload::run_example(page, run_donttest = TRUE, quiet = TRUE)
}
message("end-to-end: every test and example ran with ", python)

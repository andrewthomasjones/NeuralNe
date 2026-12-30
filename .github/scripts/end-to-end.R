# Run every test and example of the R package with the real Python package, and fail if a test is skipped.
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

done <- as.data.frame(testthat::test_local(reporter = "summary", load_package = "none", stop_on_failure = TRUE))
if (any(done$skipped)) {
  stop("Skipped: ", toString(done$test[done$skipped]))
}

for (page in list.files("man", "[.]Rd$", full.names = TRUE)) {
  message("Examples of ", basename(page))
  pkgload::run_example(page, run_donttest = TRUE, quiet = TRUE)
}
message("end-to-end: every test and example ran with ", python)

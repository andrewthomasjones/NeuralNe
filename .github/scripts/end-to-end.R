# Run every test and example of the R package, and the code in README.md, with the real Python package.
# Fails if a test is skipped for any reason but the system it runs on, or if README.md shows other
# output than its code gives.
# Usage, from the root of the repository: Rscript .github/scripts/end-to-end.R path/to/python [part]
# The path is used as given, since a link leads out of its environment. The part is "tests" or
# "examples" (with README.md); by default both.
given <- commandArgs(trailingOnly = TRUE)
python <- given[1L]
parts <- if (length(given) > 1L) given[2L] else c("tests", "examples")
stopifnot(file.exists(python), parts %in% c("tests", "examples"))
if (!startsWith(python, "/") && !grepl("^[A-Za-z]:", python)) {
  python <- file.path(getwd(), python)
}
Sys.setenv(NOT_CRAN = "true", R_USER_CACHE_DIR = tempfile("cache-"))
options(NeuralNe.python = python)
pkgload::load_all(quiet = TRUE)

if ("tests" %in% parts) {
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
}

if ("examples" %in% parts) {
  for (page in list.files("man", "[.]Rd$", full.names = TRUE)) {
    message("Examples of ", basename(page))
    pkgload::run_example(page, run_donttest = TRUE, quiet = TRUE)
  }

  # All of README.md's R code in one go, but for blocks below a line that says not to run them.
  lines <- readLines("README.md", encoding = "UTF-8")
  starts <- grep("^``` ?[rR]$", lines)
  stopifnot(identical(starts, grep("^\\s*[`~]{3,}\\s*[{]?[rR]\\b", lines))) # no other way to start one
  previous <- vapply(starts, function(start) {
    i <- start - 1L
    while (i >= 1L && !nzchar(trimws(lines[i]))) {
      i <- i - 1L
    }
    return(i >= 1L && lines[i] == "<!-- not run -->")
  }, logical(1L))
  starts <- starts[!previous]
  stopifnot(length(starts) > 0L)
  blocks <- lapply(starts, function(start) {
    end <- start + which(lines[-seq_len(start)] == "```")[1L]
    return(lines[seq(start + 1L, end - 1L)])
  })
  code <- unlist(blocks)
  output <- startsWith(code, "#>")
  printed <- trimws(capture.output(source(exprs = parse(text = code[!output]), print.eval = TRUE)), "right")
  shown <- trimws(sub("^#> ?", "", code[output]), "right")
  if (!length(shown) || !identical(shown, printed)) {
    message("README.md's code prints:\n", paste(printed, collapse = "\n"))
    stop("README.md shows something else:\n", paste(shown, collapse = "\n"))
  }
}
message("end-to-end: ", toString(parts), " ran with ", python)

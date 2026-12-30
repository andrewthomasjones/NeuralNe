# The files in inst/extdata, which inst/scripts/example.R makes and the examples use.
example_file <- function(name) {
  return(system.file("extdata", name, package = "NeuralNe", mustWork = TRUE))
}

test_that("the result that comes with the package is as estimate_ne() gives now", {
  result <- readRDS(example_file("estimates.rds"))
  expect_s3_class(result, "ne_estimates")
  expect_named(result, names(estimates()))
  # The columns of its tables too, where they don't depend on the intervals or the check asked for.
  tables <- c("samples", "files", "mixtures")
  expect_identical(lapply(result[tables], names), lapply(estimates()[tables], names))
  expect_gt(nrow(result$mixtures), 0L)
  found <- result$estimates
  expect_lt(found$lower_95, 100.0) # the Ne it was simulated with
  expect_gt(found$upper_95, 100.0)
  expect_identical(result$files$file, "lake.gen")
  expect_false(is.null(result$checks))
  expect_identical(nrow(summary(result)), 1L)
  expect_false(is.na(diagnostics(result)$kept_step))
  expect_s3_class(plot(result), "ggplot")
  expect_s3_class(plot(result$models[[1L]]), "ggplot")
})

test_that("the example data are those that the model and the result were made for", {
  # Written again, as Git may have changed the ends of the lines on Windows.
  copy <- withr::local_tempfile()
  connection <- file(copy, "wb")
  writeLines(readLines(example_file("lake.gen")), connection)
  close(connection)
  expect_identical(unname(tools::md5sum(copy)), "183e8e016ae596a73ae1ae1a4cfb4657")
})

test_that("nothing of the machine they were made on is in the example files", {
  record <- readLines(example_file(file.path("model", "meta.json")), warn = FALSE)
  result <- deparse1(readRDS(example_file("estimates.rds")))
  expect_no_match(paste(record, collapse = ""), "/Users/|/home/|/private/|cpu_model")
  expect_no_match(result, "/Users/|/home/|/private/")
})

test_that("the small model gives the same estimate again", {
  skip_on_cran()
  skip_if_not(has_neuralne(), "neuralne is not installed")
  again <- estimate_ne(
    example_file("lake.gen"), model = example_file("model"), cache_dir = withr::local_tempdir(), verbose = FALSE
  )
  # To a part in a thousand, as sums differ a little between machines.
  expect_equal(again$estimates$estimate, readRDS(example_file("estimates.rds"))$estimates$estimate, tolerance = 1e-3)
})

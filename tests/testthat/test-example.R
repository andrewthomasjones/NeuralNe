# The files in inst/extdata, which inst/scripts/example.R makes and the examples use.
example_file <- function(name) {
  return(system.file("extdata", name, package = "NeuralNe", mustWork = TRUE))
}

test_that("the result that comes with the package is as estimate_ne() gives now", {
  result <- readRDS(example_file("estimates.rds"))
  expect_s3_class(result, "ne_estimates")
  expect_named(result, names(estimates()))
  found <- result$estimates
  expect_true(found$lower_95 < 100.0 && found$upper_95 > 100.0) # the Ne it was simulated with
  expect_identical(result$files$file, "lake.gen")
  expect_false(is.null(result$checks))
  expect_identical(nrow(summary(result)), 1L)
  expect_false(is.na(diagnostics(result)$kept_step))
  expect_s3_class(plot(result), "ggplot")
  expect_s3_class(plot(result$models[[1L]]), "ggplot")
})

test_that("nothing of the machine they were made on is in the example files", {
  record <- readLines(example_file(file.path("model", "meta.json")), warn = FALSE)
  result <- paste(deparse(readRDS(example_file("estimates.rds"))), collapse = "")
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

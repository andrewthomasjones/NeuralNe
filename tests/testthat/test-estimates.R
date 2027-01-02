test_that("a visible part outside the prior is from one percent", {
  expect_false(visibly_outside_prior(data.frame(below_prior = 0.0099, above_prior = 0.0)))
  expect_true(visibly_outside_prior(data.frame(below_prior = 0.0, above_prior = 0.01)))
})

test_that("each estimate is a row, with its intervals, and its shares outside the prior apart", {
  expect_identical(estimates()$estimates, data.frame(
    dataset = c("c.gen, population 2", "a.gen, b.gen"), population = c(2L, NA), estimate = c(125.55, 80.0),
    lower_50 = c(47.25, 60.0), upper_50 = c(336.9, 100.5), lower_99.5 = c(12.74, 20.5), upper_99.5 = c(1431.2, 300.0)
  ))
  expect_identical(estimates()$outside_prior, data.frame(
    dataset = c("c.gen, population 2", "a.gen, b.gen"), population = c(2L, NA),
    below_prior = c(0.0, 0.0002), above_prior = c(0.04, 0.0)
  ))
  expect_identical(as.data.frame(estimates()), estimates()$estimates)
})

test_that("posteriors, samples and what was left out say which estimate they are of", {
  result <- estimates()
  names <- c("c.gen, population 2", "a.gen, b.gen")
  expect_identical(result$posteriors, data.frame(
    dataset = rep(names, each = 3L), population = rep(c(2L, NA), each = 3L),
    probability = rep(c(0.25, 0.5, 0.75), 2L), ne = c(47.25, 125.55, 336.9, 60.0, 80.0, 100.5)
  ))
  expect_identical(result$samples, data.frame(
    dataset = names[c(1L, 2L, 2L)], population = c(2L, NA, NA), sample = c(1L, 1L, 2L), generation = c(NA, 0L, 4L),
    individuals = c(12L, 10L, 8L), loci = c(40L, 39L, 39L), missing_rate = c(0.125, 0.0, 0.0),
    missing_cutoff = c(0.5, 0.25, 0.25)
  ))
  expect_identical(result$dropped$individuals, data.frame(
    dataset = names[c(1L, 1L, 2L)], population = c(2L, 2L, NA), sample = c(1L, 1L, 2L),
    individual = c("n7", "n9", "b1")
  ))
  expect_identical(result$mixtures, data.frame(
    dataset = names[c(1L, 1L, 2L)], population = c(2L, 2L, NA), weight = c(0.25, 0.75, 1.0),
    mean = c(2.0, 2.125, 1.9), sd = c(0.25, 0.5, 0.125)
  ))
  expect_identical(result$files, data.frame(
    dataset = names[c(1L, 2L, 2L)], population = c(2L, NA, NA), file = c("c.gen", "a.gen", "b.gen")
  ))
  expect_identical(result$dropped$loci, data.frame(dataset = names[1L], population = 2L, locus = "L3"))
})

test_that("a model's record is plain vectors and a data frame", {
  model <- estimates()$models[[1L]]
  expect_s3_class(model, "ne_model")
  expect_identical(model$settings$prior, c(10.0, 2000.0))
  expect_true("sampling" %in% names(model$settings))
  expect_null(model$settings$sampling)
  expect_identical(model$calibration, c(
    datasets = 16.0, rmse = 0.5, coverage_gap = NaN, coverage_95 = 0.875
  ))
  expect_identical(model$history, data.frame(
    step = c(10.0, 20.0), loss = c(1.5, 1.25), elapsed = c(30.0, 90.0), training_loss = c(1.75, 1.0)
  ))
})

test_that("a result is the same after it is saved", {
  file <- withr::local_tempfile()
  saveRDS(estimates(), file)
  expect_identical(readRDS(file), estimates())
})

test_that("printing shows the estimates and names those outside the prior", {
  expect_snapshot(print(estimates()))
})

test_that("large estimates are written out", {
  result <- estimates()
  result$estimates$estimate[1L] <- 100000.0
  expect_output(print(result), "100,000", fixed = TRUE)
})

test_that("the data check is one table for all estimates, if it was asked for", {
  expect_null(estimates()$checks)
  expect_true("checks" %in% names(estimates()))
  value <- jsonlite::fromJSON(testthat::test_path("fixtures", "estimates.json"), simplifyVector = FALSE)
  value[[1L]]$checks <- list(
    statistic = list("he[1]", "r2[1]"), observed = list(0.25, "NaN"), outside = list(TRUE, FALSE)
  )
  value[[2L]]$checks <- list(statistic = list("fb[1-2]"), observed = list(0.5), outside = list(FALSE))
  result <- new_ne_estimates(value, quote(f()))
  expect_identical(result$checks, data.frame(
    dataset = c("c.gen, population 2", "c.gen, population 2", "a.gen, b.gen"), population = c(2L, 2L, NA),
    statistic = c("he[1]", "r2[1]", "fb[1-2]"), observed = c(0.25, NaN, 0.5), outside = c(TRUE, FALSE, FALSE)
  ))
  expect_output(print(result), "Data check: 1 of 3 statistics", fixed = TRUE)
  expect_no_match(capture.output(print(estimates())), "Data check")
})

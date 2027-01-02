test_that("a summary puts the data and the model beside each estimate", {
  result <- summary(estimates())
  expect_identical(result$estimate, c(125.55, 80.0))
  expect_identical(result$individuals, c("12", "10, 8"))
  expect_identical(result$generations, c(NA, "0, 4"))
  expect_identical(result$loci, c(40L, 39L))
  expect_identical(result$individuals_dropped, c(2L, 1L))
  expect_identical(result$loci_dropped, c(1L, 0L))
  expect_identical(result$coverage_95, c(0.875, 0.96))
  expect_snapshot(print(result))
})

test_that("some columns of a summary print as a data frame", {
  some <- summary(estimates())[c("dataset", "estimate")]
  expect_output(print(some), "125.55", fixed = TRUE)
  expect_no_match(capture.output(print(some)), "posterior median")
})

test_that("shares near none and near all are not shown as either", {
  expect_identical(vapply(c(0.0, 0.00002, 0.0013, 0.04, 0.9949, 0.9951, 0.99999, 1.0), as_percent, ""), c(
    "0 %", "under 0.1 %", "0.13 %", "4 %", "99 %", "99.5 %", "99.9 %", "100 %"
  ))
})

test_that("populations of one file are told apart", {
  result <- estimates()
  second <- result$samples[1L, ]
  second$population <- 3L
  result$samples <- rbind(result$samples, second)
  expect_identical(summary(result)$individuals, c("12", "10, 8"))
})

test_that("diagnostics have a row for each model, whatever they are given as", {
  result <- estimates()
  found <- diagnostics(result)
  expect_identical(found$dataset, c("c.gen, population 2", "a.gen, b.gen"))
  expect_identical(found$stop_reason, c("stopped improving", "time limit"))
  expect_identical(found$steps, c(20.0, 20.0))
  expect_identical(found$minutes, c(1.5, 1.5))
  expect_identical(found$kept_step, c(NA_real_, NA_real_)) # not sent by version 0.1.0a1
  expect_identical(found$lowest_loss, exp(c(1.25, 1.0)))
  expect_identical(found$rmse, c(0.5, 0.25))
  expect_identical(basename(found$directory), c("m1", "m2"))
  expect_identical(diagnostics(result$models), found[names(found) != "dataset" & names(found) != "population"])
  expect_identical(diagnostics(result$models[[1L]]), diagnostics(result$models)[1L, ])
})

test_that("diagnostics refuse anything else, and take a model that was never checked", {
  for (wrong in list(list(), 1L, NULL, list(1L), data.frame(a = 1L))) {
    expect_error(diagnostics(wrong), "estimate_ne", class = "NeuralNe_error_invalid_input")
  }
  model <- estimates()$models[[1L]]
  model$history <- model$history[0L, ]
  found <- diagnostics(model)
  expect_identical(c(found$steps, found$minutes, found$lowest_loss), c(0.0, 0.0, NA))
})

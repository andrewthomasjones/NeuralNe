test_that("the data check is a data frame, with NA for what doesn't apply", {
  local_stand_in()
  table <- check_data("a.gen")
  expect_identical(table, data.frame(
    dataset = c("a.gen", "a.gen, b.gen"), population = c(2L, NA), statistic = c("he[1]", "fb[1-2]"),
    observed = c(0.39, NaN), q01 = c(0.16, -0.2), q05 = c(0.2, -0.1), q50 = c(0.31, 0.0), q95 = c(0.43, 0.1),
    q99 = c(0.47, 0.2), fraction_below = c(0.885, 0.5), outside = c(FALSE, TRUE)
  ))
  file <- file.path("~", "a.gen")
  sent <- request_of(check_data(file, generations = c(0L, 3L), n = 50L, prior = c(20L, 900L)))
  expect_setequal(names(sent), names(formals(check_data)))
  expect_identical(sent$files, path.expand(file))
  expect_identical(
    sent[c("generations", "n", "prior")], list(generations = list(0L, 3L), n = 50L, prior = list(20L, 900L))
  )
  expect_error(check_data(1L), "files", class = "NeuralNe_error_invalid_input")
})

test_that("the real Python package checks data that NeuralNe simulated", {
  skip_on_cran()
  skip_if_not(has_neuralne(), "neuralne is not installed")
  file <- withr::local_tempfile(fileext = ".gen")
  simulate_pop(100L, 10L, 40L, path = file)
  table <- check_data(file, n = 20L)
  expect_contains(table$statistic, c("he[1]", "r2[1]"))
  expect_false(anyNA(table$observed))
})

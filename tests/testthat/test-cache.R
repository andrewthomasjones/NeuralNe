test_that("ne_cache_dir() follows R_USER_CACHE_DIR and names the package", {
  withr::local_envvar(R_USER_CACHE_DIR = file.path(tempdir(), "user-cache"))
  expect_identical(
    ne_cache_dir(),
    file.path(tempdir(), "user-cache", "R", "NeuralNe")
  )
})

test_that("kept models are a data frame, with several values as text", {
  local_stand_in()
  models <- ne_cache_models()
  expect_identical(basename(models$directory), c("one", "two"))
  expect_identical(models$sample_sizes, c("30", "20, 25"))
  expect_identical(models$generations, c(NA, "0, 4"))
  expect_identical(models$sampling, c(NA, "II"))
  expect_identical(models$min_sample_size, c("exact", "12"))
  expect_identical(models$prior, c("10, 2000", "10, 100000"))
  expect_identical(models$missing_range, c(NA, "0.1, 0.2"))
  expect_identical(models$bytes, c(180737.0, 5e9)) # more than an integer holds
  expect_identical(models$created, as.POSIXct(c("2026-12-30 03:35:48", "2026-12-31 00:00:01"), tz = "UTC"))
})

test_that("the cache's size and what is cleared come from the folder asked for", {
  local_stand_in()
  folder <- file.path("~", "kept")
  expect_identical(ne_cache_size(), c(models = 5e9, simulations = 0.0, checkpoints = 676349.0))
  expect_identical(request_of(ne_cache_size(folder)), list(cache_dir = path.expand(folder)))
  expect_identical(request_of(ne_cache_models())$cache_dir, ne_cache_dir())
  expect_invisible(ne_cache_clear())
  expect_identical(ne_cache_clear(), 676349.0)
  expect_identical(request_of(ne_cache_clear())$what, list("models", "simulations", "checkpoints"))
  expect_identical(request_of(ne_cache_clear("kept", "checkpoints")), list(cache_dir = "kept", what = "checkpoints"))
  local_mocked_bindings(call_python = function(...) stop("started", call. = FALSE))
  for (wrong in list(character(), NA_character_, TRUE)) {
    expect_error(ne_cache_clear(what = wrong), "kinds of files", class = "NeuralNe_error_invalid_input")
  }
})

test_that("the real Python package clears only what it is asked to", {
  skip_on_cran()
  skip_if_not(has_neuralne(), "neuralne is not installed")
  folder <- withr::local_tempdir()
  other <- file.path(folder, "mine.txt")
  file.create(other)
  expect_identical(nrow(ne_cache_models(folder)), 0L)
  expect_identical(sum(ne_cache_size(folder)), 0.0)
  expect_identical(ne_cache_clear(folder), 0.0)
  expect_true(file.exists(other))
})

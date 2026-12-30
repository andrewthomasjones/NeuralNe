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
  expect_identical(models$prior[1L], "10, 2000")
  expect_identical(as_one_text(list(10.0, 100000.0)), "10, 100000") # not as whole numbers, as Python sends them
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

test_that("the real Python package clears only what it is asked to, and only what is its own", {
  skip_on_cran()
  skip_if_not(has_neuralne(), "neuralne is not installed")
  folder <- withr::local_tempdir()
  expect_identical(nrow(ne_cache_models(folder)), 0L)
  # Files with the names that Python gives its own, and one of the user's among them.
  part <- file.path(folder, "v1")
  named <- c(
    models = file.path("models", "0123456789abcdef", "S9_L40", "small", "model.pt"),
    simulations = file.path("simulations", "S9_L40_0123456789abcdef.pt"),
    checkpoints = file.path("checkpoints", "S9_L40_0123456789abcdef.pt"), mine = file.path("simulations", "mine.txt")
  )
  files <- stats::setNames(file.path(part, named), names(named))
  for (name in names(files)) {
    dir.create(dirname(files[[name]]), recursive = TRUE, showWarnings = FALSE)
    writeBin(raw(match(name, names(files)) * 10L), files[[name]])
  }
  expect_identical(ne_cache_size(folder), c(models = 10.0, simulations = 20.0, checkpoints = 30.0))
  expect_identical(ne_cache_clear(folder, "checkpoints"), 30.0)
  expect_identical(file.exists(files), c(TRUE, TRUE, FALSE, TRUE))
  expect_identical(ne_cache_clear(folder), 30.0)
  expect_identical(file.exists(files), c(FALSE, FALSE, FALSE, TRUE))
})

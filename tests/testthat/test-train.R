test_that("the models that Python trained are returned, with what was asked for", {
  local_stand_in()
  expect_snapshot({
    models <- train_ne_model(c("a.gen", "b.gen"), cache_dir = "caches", seed = 7L)
  })
  sent <- jsonlite::fromJSON(models[[1L]]$directory, simplifyVector = FALSE)$arguments
  expect_setequal(names(sent), setdiff(names(formals(train_ne_model)), "verbose"))
  expect_identical(sent$files, list("a.gen", "b.gen"))
  expect_identical(sent[c("seed", "cache_dir")], list(seed = 7L, cache_dir = "caches"))
  expect_identical(sent$training$batch_size, 64L)

  expect_length(models, 2L)
  expect_s3_class(models[[2L]], "ne_model")
  expect_identical(basename(model_folders(models[2L])), "m2")
  expect_identical(models[[2L]]$history$loss, c(1.0, 1.125))
  expect_no_message(train_ne_model("a.gen", verbose = FALSE))
  said <- testthat::capture_messages(train_ne_model("a.gen", generations = c(0L, 4L)))
  expect_match(said, "`sampling` is \"unknown\"", fixed = TRUE, all = FALSE)
  expect_error(train_ne_model("a.gen", verbose = "no"), "verbose", class = "NeuralNe_error_invalid_input")
})

test_that("a model prints as a few lines", {
  model <- new_ne_model(list(
    directory = "m1", reused = FALSE, stop_reason = "max_time", calibration = list(rmse = 0.5),
    settings = list(
      sample_sizes = list(30L, 25L), generations = list(0L, 4L), n_loci = 500L, markers = "snps",
      prior = list(10.0, 100000.0)
    ),
    history = list(step = list(100L, 146L), loss = list(1.5, 1.25))
  ))
  expect_snapshot(print(model))
  model$kept_step <- 100L
  expect_output(print(model), "146 steps; stopped at the time limit; kept the network of step 100\n", fixed = TRUE)
  model$settings$generations <- NULL
  expect_no_match(capture.output(print(model)), "generations")
})

test_that("a model is loaded from its folder", {
  local_stand_in()
  model <- load_ne_model("m1")
  expect_s3_class(model, "ne_model")
  expect_true(model$reused)
  expect_identical(diagnostics(model)$kept_step, 10.0)
  expect_identical(basename(model_folders(model)), "m1")
  folder <- file.path("~", "m1")
  full <- normalizePath(path.expand(folder), mustWork = FALSE)
  expect_identical(request_of(load_ne_model(folder)), list(directory = full))
  here <- withr::local_tempdir()
  dir.create(file.path(here, "m2"))
  sent <- withr::with_dir(here, request_of(load_ne_model("m2")))
  expect_identical(sent$directory, normalizePath(file.path(here, "m2")))
  for (wrong in list(c("a", "b"), "", NULL, model)) {
    expect_error(load_ne_model(wrong), "one folder", class = "NeuralNe_error_invalid_input")
  }
})

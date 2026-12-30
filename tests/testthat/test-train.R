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
  expect_identical(models[[2L]]$history, data.frame(step = c(10.0, 20.0), loss = c(1.5, 1.25)))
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
  model$settings$generations <- NULL
  expect_no_match(capture.output(print(model)), "generations")
})

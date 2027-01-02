# R and the real Python package together, as a user would use them, on the example data.
example <- function() system.file("extdata", "simulated.gen", package = "NeuralNe", mustWork = TRUE)

# The least training that gives a model.
quick <- function() {
  return(train_control(
    "small", max_steps = 20L, eval_every = 10L, batch_size = 8L, n_validation = 16L, n_calibration = 16L
  ))
}

# What a call returns, says and warns of.
watch <- function(code) {
  seen <- new.env()
  said <- testthat::capture_messages({
    result <- withCallingHandlers(code, NeuralNe_warning = function(warning) {
      seen$codes <- c(seen$codes, warning$code)
      return(rlang::cnd_muffle(warning))
    })
  })
  return(list(result = result, said = said, warned = seen$codes))
}

test_that("a model is trained, warned of, kept, and used again", {
  skip_without_neuralne()
  cache <- withr::local_tempdir()
  ask <- function(...) {
    return(watch(estimate_ne(example(), training = quick(), cores = 1L, cache_dir = cache, ...)))
  }
  first <- ask(check = TRUE)
  expect_match(first$said, "simulated.gen: fitting an NPE model", fixed = TRUE, all = FALSE)
  expect_match(first$said, "simulated.gen: fitted an NPE model in", fixed = TRUE, all = FALSE)
  expect_contains(first$warned, "training_cut_short")
  expect_gt(nrow(first$result$checks), 0L)
  expect_false(first$result$models[[1L]]$reused)

  again <- ask()
  expect_no_match(again$said, "fitting an NPE model")
  expect_match(again$said, "already fitted", all = FALSE)
  expect_true(again$result$models[[1L]]$reused)
  expect_identical(again$result$estimates, first$result$estimates)

  # The same by hand: the kept model is listed, loaded and given.
  kept <- ne_cache_models(cache)
  expect_identical(nrow(kept), 1L)
  given <- watch(estimate_ne(example(), model = load_ne_model(kept$directory), cache_dir = cache))
  expect_identical(given$result$estimates, first$result$estimates)

  # Another prior needs another model, and why is said.
  other <- ask(prior = c(20.0, 500.0))
  expect_match(other$said, "No available trained models. Fitting an NPE model...", fixed = TRUE, all = FALSE)
  expect_no_match(other$said, "differs")
})

test_that("two sessions can train the same model in one cache at once", {
  skip_without_neuralne()
  folder <- withr::local_tempdir()
  request <- list(
    files = example(), training = unclass(quick()), cores = 1L, cache_dir = file.path(folder, "cache")
  )
  runs <- lapply(1L:2L, function(i) {
    files <- file.path(folder, paste0(c("request", "result", "log"), i))
    names(files) <- c("request", "result", "log")
    write_request("train_ne_model", request, files[["request"]])
    return(list(files = files, process = start_python(find_python(), files)))
  })
  withr::defer(for (run in runs) stop_python(run$process))
  answers <- lapply(runs, function(run) {
    listen(run$process, on_progress = NULL)
    return(jsonlite::fromJSON(run$files[["result"]], simplifyVector = FALSE))
  })
  for (answer in answers) {
    expect_true(answer$ok, info = answer$error$message)
    # Each began before the other had finished, or it would have used that one's model.
    expect_false(answer$value[[1L]]$reused)
  }
  expect_identical(answers[[1L]]$value[[1L]]$directory, answers[[2L]]$value[[1L]]$directory)
  expect_identical(nrow(ne_cache_models(request$cache_dir)), 1L)
  expect_s3_class(load_ne_model(answers[[1L]]$value[[1L]]$directory), "ne_model")
})

test_that("a linkage map is used in full, and must have every locus", {
  skip_without_neuralne()
  folder <- withr::local_tempdir()
  loci <- read_genepop(example())$loci
  place <- data.frame(locus = loci, chromosome = seq_along(loci) %% 5L + 1L, position = seq_along(loci) / 2.0)
  map <- file.path(folder, "map.csv")
  utils::write.csv(place, map, row.names = FALSE)
  ask <- function(...) {
    return(watch(estimate_ne(example(), linkage = map, cores = 1L, cache_dir = folder, ...))$result)
  }
  trained <- ask(training = quick(), max_sims = 16L)
  model <- trained$models[[1L]]
  expect_identical(model$settings$linkage, "map")
  expect_identical(ne_cache_models(folder)$linkage, "map")
  expect_identical(ask(model = model)$estimates, trained$estimates)
  refused <- "NeuralNe_error_invalid_input"
  expect_error(estimate_ne(example(), model = model), "(fitted|trained) on a linkage map", class = refused)

  place$chromosome[[3L]] <- NA
  utils::write.csv(place, map, row.names = FALSE)
  expect_error(ask(), "have no chromosome there", class = refused)
  expect_error(check_data(example(), linkage = map), loci[[3L]], class = refused)
})

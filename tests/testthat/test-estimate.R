test_that("every argument reaches Python under its own name, with its default", {
  local_stand_in()
  caches <- withr::local_tempdir()
  withr::local_envvar(R_USER_CACHE_DIR = caches)
  result <- estimate_ne("c.gen", verbose = FALSE)
  request <- jsonlite::fromJSON(result$models[[1L]]$directory, simplifyVector = FALSE)
  expect_identical(request$`function`, "estimate_ne")
  sent <- request$arguments
  expect_setequal(names(sent), setdiff(names(formals(estimate_ne)), c("verbose", "check")))
  expect_identical(sent$training, list(
    network = "default", learning_rate = 0.001, lr_cuts = 3L, lr_factor = 0.5, patience = 5L, eval_every = 100L,
    max_steps = NULL, grad_clip = 1L, batch_size = 64L, n_validation = 1024L, n_calibration = 1024L,
    augment = list(), device = "cpu", resume = TRUE
  ))
  expect_identical(sent$prior, list(10L, 2000L))
  expect_null(sent$model)
  expect_true(startsWith(sent$cache_dir, caches))
  expect_identical(result$call, quote(estimate_ne("c.gen", verbose = FALSE)))
})

# A default as Python writes it.
in_python <- function(value) {
  if (is.null(value)) {
    return("None")
  }
  if (length(value) == 0L) {
    return("()")
  }
  if (is.logical(value)) {
    return(if (value) "True" else "False")
  }
  written <- if (is.character(value)) encodeString(value, quote = "\"") else as.character(value)
  return(if (length(written) > 1L) paste0("(", toString(written), ")") else written)
}

test_that("the defaults are those of the Python package", {
  folder <- test_path("..", "..", "python", "src", "neuralne")
  skip_if_not(dir.exists(folder), "the Python source is not here")
  # The defaults written between two lines of a file, one to a line, by name.
  defaults <- function(file, from, to) {
    code <- readLines(file.path(folder, file), encoding = "UTF-8")
    code <- code[seq(grep(from, code, fixed = TRUE)[1L], length(code))]
    if (grepl(to, code[1L], fixed = TRUE)) {
      # All on one line, where no default has a comma in it.
      inside <- sub("\\) -> .*$", "", sub("^[^(]*\\(", "", code[1L]))
      code <- c(paste0("    ", strsplit(inside, ", ", fixed = TRUE)[[1L]]), to)
    }
    code <- grep("^    \\w+: .* = ", code[seq_len(grep(to, code, fixed = TRUE)[1L])], value = TRUE)
    return(stats::setNames(sub(",?$", "", sub("^.* = ", "", code)), sub("^ *(\\w+):.*$", "\\1", code)))
  }
  python <- defaults("api.py", "def estimate_ne(", ") -> ")
  same <- setdiff(names(python), c("training", "progress"))
  expect_setequal(c("files", same, "training", "verbose"), names(formals(estimate_ne)))
  # Those that people give without their names.
  expect_identical(names(formals(estimate_ne))[1L:3L], c("files", "generations", "prior"))
  ours <- vapply(formals(estimate_ne)[same], function(value) in_python(eval(value)), "")
  expect_identical(ours, python[same])

  for (name in c("train_ne_model", "check_data", "simulate_pop", "read_genepop")) {
    python <- defaults("api.py", paste0("def ", name, "("), ") -> ")
    python <- python[!names(python) %in% c("training", "progress")]
    python[] <- sub("^([0-9]+)[.]0$", "\\1", python)
    expect_gt(length(python), 0L)
    function_here <- get(name)
    expect_contains(names(formals(function_here)), names(python))
    ours <- vapply(formals(function_here)[names(python)], function(value) in_python(eval(value)), "")
    expect_identical(ours, python, label = name)
  }

  python <- defaults("settings.py", "class TrainingOptions", "def __post_init__")
  ours <- vapply(train_control(), in_python, "")
  python[["learning_rate"]] <- as.character(as.numeric(python[["learning_rate"]]))
  python[["grad_clip"]] <- as.character(as.numeric(python[["grad_clip"]]))
  expect_identical(ours, python)
})

test_that("arguments that can't be sent are refused before Python starts", {
  local_mocked_bindings(call_python = function(...) stop("started", call. = FALSE))
  refused <- function(...) expect_error(estimate_ne(...), class = "NeuralNe_error_invalid_input")
  refused(files = 5L)
  refused(files = character())
  refused(files = NA_character_)
  refused("a.gen", training = list(network = "small"))
  refused("a.gen", cache_dir = c("a", "b"))
  refused("a.gen", model = 5L)
  refused("a.gen", model = list())
  refused("a.gen", verbose = NA)
  refused("a.gen", check = NA)
})

test_that("the data check is asked for only if wanted", {
  asked <- function(...) as_arguments(list(files = "a.gen", ...))
  expect_true(asked(check = TRUE)$check)
  expect_named(asked(check = FALSE), "files") # an older neuralne does not know it
})

test_that("a folder may start with ~", {
  place <- file.path("~", "place")
  expect_identical(as_cache_dir(place), path.expand(place))
  local_stand_in()
  result <- estimate_ne("a.gen", linkage = place, verbose = FALSE)
  sent <- jsonlite::fromJSON(result$models[[1L]]$directory)$arguments
  expect_identical(sent$linkage, path.expand(place))
})

test_that("models are given as folders, models or both", {
  one <- list(directory = "m1", stop_reason = "plateau")
  class(one) <- "ne_model"
  expect_null(model_folders(NULL))
  expect_identical(model_folders(one), "m1")
  expect_identical(model_folders(list(one, "m2")), c("m1", "m2"))
  expect_identical(model_folders("~/m"), path.expand("~/m"))
})

test_that("a log shows each stage, a model used again, and advice on the sampling plan", {
  local_stand_in()
  withr::local_options(cli.dynamic = FALSE)
  expect_snapshot(invisible(estimate_ne(c("a.gen", "b.gen"), generations = c(0L, 4L))))
  expect_no_message(estimate_ne("a.gen", verbose = FALSE))
  # A model that is given has its own plan, so there is no advice on the plan.
  said <- testthat::capture_messages(estimate_ne("a.gen", generations = c(0L, 4L), model = "m"))
  expect_gt(length(said), 0L)
  expect_false(any(grepl("sampling", said, fixed = TRUE)))
})

test_that("training options print one to a line", {
  expect_snapshot(print(train_control(augment = c("flip", "permute"))))
})

test_that("a real estimate comes back, and its model can be used again", {
  skip_without_neuralne()
  folder <- withr::local_tempdir()
  file <- file.path(folder, "a.gen")
  write_genepop(simulate_pop(ne = 80L, sample_size = 12L, n_loci = 40L), file)
  quick <- train_control(
    "small", max_steps = 20L, eval_every = 10L, batch_size = 8L, n_validation = 16L, n_calibration = 16L
  )
  cache <- file.path(folder, "cache")
  first <- suppressWarnings(
    estimate_ne(file, ci = c(0.5, 0.9), training = quick, cores = 1L, cache_dir = cache, verbose = FALSE),
    classes = "NeuralNe_warning"
  )
  found <- first$estimates
  expect_false(is.unsorted(c(found$lower_90, found$lower_50, found$estimate, found$upper_50, found$upper_90)))
  expect_identical(first$posteriors$ne[first$posteriors$probability == 0.5], found$estimate)
  expect_identical(nrow(first$posteriors), 199L)
  expect_identical(first$models[[1L]]$history$step, c(10.0, 20.0))
  again <- suppressWarnings(
    estimate_ne(file, model = first$models, verbose = FALSE), classes = "NeuralNe_warning"
  )
  expect_identical(again$estimates$estimate, found$estimate)
  expect_error(
    estimate_ne(file, max_time = -1L, verbose = FALSE), "or NULL for no limit", class = "NeuralNe_error_invalid_input"
  )
})

test_that("estimate_ne asks for progress without the loss, and train_ne_model with it", {
  local_stand_in()
  seen <- new.env()
  local_mocked_bindings(show_progress = function(max_time, ..., show_loss = TRUE) {
    seen$show_loss <- show_loss
    return(list(event = function(event) NULL, wait = function() NULL))
  })
  estimate_ne("a.gen")
  expect_false(seen$show_loss)
  train_ne_model("a.gen")
  expect_true(seen$show_loss)
})

state_of <- function(..., seconds = 0L, lowest = Inf) {
  event <- utils::modifyList(list(label = "a.gen", number = 1L, count = 1L), list(...))
  return(list(event = event, since = Sys.time() - seconds, lowest = lowest))
}

test_that("the bar says what is being done and counts the time itself", {
  expect_identical(as_progress(state_of(stage = "checking", done = 0L), 3600L), "checking, file: a.gen")
  expect_identical(
    as_progress(state_of(stage = "simulating", done = 0L), 3600L), "simulating, file: a.gen"
  )
  expect_identical(
    as_progress(state_of(stage = "simulating", done = 3L, total = 34L, number = 2L, count = 5L), 3600L),
    "simulating 2 of 5, batch 3 of 34, file: a.gen"
  )
  expect_identical(
    as_progress(state_of(stage = "training", done = 1200L, loss = -0.5, seconds = 250L, lowest = -0.8), 3600L),
    "fitting an NPE model, step 1200, 4 min 10 s of at most 1 h, current loss: 0.607, lowest loss so far: 0.449"
  )
  expect_identical(
    as_progress(state_of(stage = "training", done = 0L), NULL), "fitting an NPE model, step 0, 0 s"
  )
  expect_identical(
    as_progress(state_of(stage = "trained", done = 9L), 3600L), "fitting an NPE model, testing the model"
  )
})

test_that("durations are short", {
  expect_identical(
    vapply(c(0.2, 59.0, 60.0, 3725.0, 90000.0), as_duration, ""), c("0 s", "59 s", "1 min", "1 h 2 min", "25 h")
  )
  expect_identical(each_up_to(Inf), "")
  expect_identical(each_up_to(NULL), "")
})

test_that("the bar follows each event, and the clock in between", {
  drawn <- new.env()
  local_mocked_bindings(
    cli_progress_bar = function(...) "bar",
    cli_progress_update = function(id, extra, ...) assign(id, c(drawn[[id]], extra$text), envir = drawn),
    .package = "cli"
  )
  progress <- show_progress(60L, dynamic = TRUE)
  progress$wait() # before Python says anything
  expect_no_message(progress$event(list(label = "a.gen", stage = "training", done = 7L, number = 1L, count = 1L)))
  Sys.sleep(1.1)
  progress$wait()
  expect_identical(drawn$bar[1L], "fitting an NPE model, step 7, 0 s of at most 1 min")
  expect_match(drawn$bar[2L], "step 7, [1-9] s of", fixed = FALSE)
  expect_length(drawn$bar, 2L)
})

test_that("the lowest loss so far is shown, for each model, and that of the network kept", {
  drawn <- new.env()
  local_mocked_bindings(
    cli_progress_bar = function(...) "bar",
    cli_progress_update = function(id, extra, ...) assign(id, extra$text, envir = drawn), .package = "cli"
  )
  progress <- show_progress(NULL, dynamic = TRUE)
  event <- function(stage, loss, number = 1L) {
    return(list(label = "a.gen", stage = stage, done = 1L, elapsed = 0L, number = number, count = 2L, loss = loss))
  }
  suppressMessages(progress$event(event("training", -0.8)))
  progress$event(event("training", 0.5))
  expect_match(drawn$bar, "current loss: 1.65, lowest loss so far: 0.449", fixed = TRUE)
  progress$event(event("training", "NaN"))
  expect_match(drawn$bar, "current loss: NaN, lowest loss so far: 0.449", fixed = TRUE)
  expect_message(progress$event(event("trained", -0.8)), "kept the best network, loss 0.449", fixed = TRUE)
  progress$event(event("training", 0.5, number = 2L))
  expect_match(drawn$bar, "current loss: 1.65, lowest loss so far: 1.65", fixed = TRUE)
})

test_that("a run that is continued shows the time spent before", {
  drawn <- new.env()
  local_mocked_bindings(
    cli_progress_bar = function(...) "bar",
    cli_progress_update = function(id, extra, ...) assign(id, extra$text, envir = drawn), .package = "cli"
  )
  progress <- show_progress(3600L, dynamic = TRUE)
  progress$event(list(label = "a.gen", stage = "training", done = 5000L, elapsed = 3000L, number = 1L, count = 1L))
  expect_identical(drawn$bar, "fitting an NPE model, step 5000, 50 min of at most 1 h")
})

test_that("how many models are trained is said when training starts, not at a data check", {
  progress <- show_progress(60L, dynamic = FALSE)
  event <- function(stage, number) list(label = "a.gen", stage = stage, done = 0L, number = number, count = 2L)
  said <- capture_messages({
    progress$event(event("checking", 1L))
    progress$event(event("checking", 2L))
  })
  expect_no_match(said, "estimates")
  first <- capture_messages(progress$event(event("simulating", 1L)))
  expect_match(first, "2 estimates", all = FALSE)
  second <- capture_messages(progress$event(event("simulating", 2L)))
  expect_no_match(second, "estimates")
})

test_that("why no trained model could be used is said, in a log and beside the bar", {
  local_mocked_bindings(
    cli_progress_bar = function(...) "bar", cli_progress_update = function(...) NULL, .package = "cli"
  )
  event <- list(label = "a.gen", stage = "simulating", done = 0L, number = 1L, count = 1L)
  for (dynamic in c(TRUE, FALSE)) {
    progress <- show_progress(60L, dynamic = dynamic)
    none <- capture_messages(progress$event(c(event, available = FALSE)))
    expect_match(
      none, "a.gen: No available trained models. Fitting an NPE model...", fixed = TRUE, all = FALSE
    )
    expect_length(none, if (dynamic) 1L else 2L)
    said <- capture_messages(progress$event(c(event, available = FALSE, differs = "prior, {maf}")))
    expect_match(
      said, "a.gen: No available trained models. Fitting an NPE model...", fixed = TRUE, all = FALSE
    )
    expect_no_match(said, "differs")
    expect_length(said, 1L)
    expect_no_message(progress$event(event))
  }
})

test_that("a simulated set is named, and the loss is hidden when asked", {
  drawn <- new.env()
  local_mocked_bindings(
    cli_progress_bar = function(...) "bar",
    cli_progress_update = function(id, extra, ...) assign(id, c(drawn[[id]], extra$text), envir = drawn),
    .package = "cli"
  )
  progress <- show_progress(60L, dynamic = TRUE, show_loss = FALSE)
  event <- function(stage, done, ...) list(label = "a.gen", stage = stage, done = done, number = 1L, count = 1L, ...)
  progress$event(event("simulating", 3L, total = 16L, data = "validation"))
  expect_identical(drawn$bar[length(drawn$bar)], "simulating validation data, batch 3 of 16, file: a.gen")
  progress$event(event("training", 20L, elapsed = 4L, loss = -0.5))
  expect_identical(drawn$bar[length(drawn$bar)], "fitting an NPE model, step 20, 4 s of at most 1 min")
  end <- capture_messages(progress$event(event("trained", 30L, elapsed = 5L, loss = -0.6)))
  expect_match(end, "a.gen: fitted an NPE model in 5 s (30 steps; kept the best network).", fixed = TRUE)

  shown <- show_progress(60L, dynamic = TRUE)
  shown$event(event("training", 20L, elapsed = 4L, loss = -0.5))
  losses <- "current loss: 0.607, lowest loss so far: 0.607"
  expect_identical(
    drawn$bar[length(drawn$bar)], paste("fitting an NPE model, step 20, 4 s of at most 1 min,", losses)
  )
  # A step without a check keeps the loss of the last one.
  shown$event(event("training", 30L, elapsed = 5L))
  expect_identical(
    drawn$bar[length(drawn$bar)], paste("fitting an NPE model, step 30, 5 s of at most 1 min,", losses)
  )
})

test_that("a spinner counts the time of work with no steps", {
  drawn <- new.env()
  done <- new.env()
  local_mocked_bindings(
    cli_progress_bar = function(...) "bar",
    cli_progress_update = function(id, extra, ...) assign(id, c(drawn[[id]], extra$text), envir = drawn),
    cli_progress_done = function(...) done$called <- TRUE,
    .package = "cli"
  )
  times <- as.POSIXct(c(0.0, 0.0, 2.4), origin = "2020-01-01", tz = "UTC")
  clock <- new.env()
  clock$tick <- 0L
  now <- function() {
    clock$tick <- clock$tick + 1L
    return(times[min(clock$tick, length(times))])
  }
  spinner <- show_spinner("simulating samples", dynamic = TRUE, now = now)
  spinner$wait()
  spinner$wait()
  spinner$done()
  expect_identical(drawn$bar[1L], "simulating samples, 0 s")
  expect_identical(drawn$bar[2L], "simulating samples, 2 s")
  expect_true(done$called)
  quiet <- show_spinner("simulating samples", dynamic = FALSE)
  expect_no_message(quiet$wait())
  quiet$done()
})

test_that("a log has one line for each stage", {
  progress <- show_progress(60L, dynamic = FALSE)
  event <- function(stage, done, ...) list(label = "a.gen", stage = stage, done = done, number = 1L, count = 1L, ...)
  expect_message(progress$event(event("simulating", 0L)), "a.gen: simulating")
  expect_message(progress$event(event("training", 0L)), "a.gen: fitting an NPE model")
  expect_no_message(progress$event(event("training", 100L, elapsed = 9L)))
  end <- event("trained", 200L, elapsed = 18L)
  expect_message(progress$event(end), "a.gen: fitted an NPE model in 18 s (200 steps)", fixed = TRUE)
})

test_that("a run that was continued ends with the time of all of it", {
  progress <- show_progress(3600L, dynamic = FALSE)
  event <- function(stage, elapsed, number = 1L) {
    return(list(label = "a.gen", stage = stage, done = 240L, elapsed = elapsed, number = number, count = 1L))
  }
  suppressMessages(progress$event(event("training", 30L)))
  expect_message(progress$event(event("trained", 18L)), "fitted an NPE model in 30 s", fixed = TRUE)
  # The next model's time starts again.
  suppressMessages(progress$event(event("training", 5L, number = 2L)))
  expect_message(progress$event(event("trained", 7L, number = 2L)), "fitted an NPE model in 7 s", fixed = TRUE)
})

test_that("progress from a Python package that does not count its models is shown", {
  progress <- show_progress(60L, dynamic = FALSE)
  event <- list(label = "a.gen", stage = "training", done = 0L)
  expect_message(progress$event(event), "a.gen: fitting an NPE model")
  state <- list(event = event, since = Sys.time())
  expect_match(as_progress(state, 60L), "^fitting an NPE model, step 0")
})

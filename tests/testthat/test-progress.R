state_of <- function(..., seconds = 0L, lowest = Inf) {
  event <- utils::modifyList(list(label = "a.gen", number = 1L, count = 1L), list(...))
  return(list(event = event, since = Sys.time() - seconds, lowest = lowest))
}

test_that("the bar says what is being done and counts the time itself", {
  expect_identical(as_progress(state_of(stage = "checking", done = 0L), 3600L), "checking: a.gen")
  expect_identical(
    as_progress(state_of(stage = "simulating", done = 0L), 3600L), "simulating: a.gen"
  )
  expect_identical(
    as_progress(state_of(stage = "simulating", done = 3L, total = 34L, number = 2L, count = 5L), 3600L),
    "simulating 2 of 5, batch 3 of 34: a.gen"
  )
  expect_identical(
    as_progress(state_of(stage = "training", done = 1200L, loss = -0.5, seconds = 250L, lowest = -0.8), 3600L),
    "training, step 1200, 4 min 10 s of at most 1 h, loss 0.607, lowest 0.449: a.gen"
  )
  expect_identical(
    as_progress(state_of(stage = "training", done = 0L), NULL), "training, step 0, 0 s: a.gen"
  )
  expect_identical(
    as_progress(state_of(stage = "trained", done = 9L), 3600L), "training, testing the model: a.gen"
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
  expect_identical(drawn$bar[1L], "training, step 7, 0 s of at most 1 min: a.gen")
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
  expect_match(drawn$bar, "loss 1.65, lowest 0.449", fixed = TRUE)
  progress$event(event("training", "NaN"))
  expect_match(drawn$bar, "loss NaN, lowest 0.449", fixed = TRUE)
  expect_message(progress$event(event("trained", -0.8)), "kept the best network, loss 0.449", fixed = TRUE)
  progress$event(event("training", 0.5, number = 2L))
  expect_match(drawn$bar, "loss 1.65, lowest 1.65", fixed = TRUE)
})

test_that("a run that is continued shows the time spent before", {
  drawn <- new.env()
  local_mocked_bindings(
    cli_progress_bar = function(...) "bar",
    cli_progress_update = function(id, extra, ...) assign(id, extra$text, envir = drawn), .package = "cli"
  )
  progress <- show_progress(3600L, dynamic = TRUE)
  progress$event(list(label = "a.gen", stage = "training", done = 5000L, elapsed = 3000L, number = 1L, count = 1L))
  expect_identical(drawn$bar, "training, step 5000, 50 min of at most 1 h: a.gen")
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

test_that("why no trained model fits is said, in a log and beside the bar", {
  local_mocked_bindings(
    cli_progress_bar = function(...) "bar", cli_progress_update = function(...) NULL, .package = "cli"
  )
  event <- list(label = "a.gen", stage = "simulating", done = 0L, number = 1L, count = 1L)
  for (dynamic in c(TRUE, FALSE)) {
    progress <- show_progress(60L, dynamic = dynamic)
    said <- capture_messages(progress$event(c(event, differs = "prior, {maf}")))
    expect_match(said, "a.gen: no trained model fits. The closest differs in: prior, {maf}.", fixed = TRUE, all = FALSE)
    expect_length(said, if (dynamic) 1L else 2L)
    expect_no_message(progress$event(event))
  }
})

test_that("a log has one line for each stage", {
  progress <- show_progress(60L, dynamic = FALSE)
  event <- function(stage, done, ...) list(label = "a.gen", stage = stage, done = done, number = 1L, count = 1L, ...)
  expect_message(progress$event(event("simulating", 0L)), "a.gen: simulating")
  expect_message(progress$event(event("training", 0L)), "a.gen: training")
  expect_no_message(progress$event(event("training", 100L, elapsed = 9L)))
  end <- event("trained", 200L, elapsed = 18L)
  expect_message(progress$event(end), "a.gen: trained in 18 s (200 steps)", fixed = TRUE)
})

test_that("a run that was continued ends with the time of all of it", {
  progress <- show_progress(3600L, dynamic = FALSE)
  event <- function(stage, elapsed, number = 1L) {
    return(list(label = "a.gen", stage = stage, done = 240L, elapsed = elapsed, number = number, count = 1L))
  }
  suppressMessages(progress$event(event("training", 30L)))
  expect_message(progress$event(event("trained", 18L)), "trained in 30 s", fixed = TRUE)
  # The next model's time starts again.
  suppressMessages(progress$event(event("training", 5L, number = 2L)))
  expect_message(progress$event(event("trained", 7L, number = 2L)), "trained in 7 s", fixed = TRUE)
})

test_that("progress from a Python package that does not count its models is shown", {
  progress <- show_progress(60L, dynamic = FALSE)
  event <- list(label = "a.gen", stage = "training", done = 0L)
  expect_message(progress$event(event), "a.gen: training")
  state <- list(event = event, since = Sys.time())
  expect_match(as_progress(state, 60L), "^training, step 0")
})

state_of <- function(..., seconds = 0L) {
  event <- utils::modifyList(list(label = "a.gen", number = 1L, count = 1L), list(...))
  return(list(event = event, since = Sys.time() - seconds))
}

test_that("the bar says what is being done and counts the time itself", {
  expect_identical(
    as_progress(state_of(stage = "simulating", done = 0L), 3600L), "a.gen: simulating"
  )
  expect_identical(
    as_progress(state_of(stage = "simulating", done = 3L, total = 34L, number = 2L, count = 5L), 3600L),
    "a.gen (2 of 5): simulating, batch 3 of 34"
  )
  expect_identical(
    as_progress(state_of(stage = "training", done = 1200L, loss = 0.12345, seconds = 250L), 3600L),
    "a.gen: training, step 1200, 4 min 10 s of at most 1 h, loss 0.123"
  )
  expect_identical(
    as_progress(state_of(stage = "training", done = 0L), NULL), "a.gen: training, step 0, 0 s"
  )
  expect_identical(
    as_progress(state_of(stage = "trained", done = 9L), 3600L), "a.gen: training, testing the model"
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
  expect_identical(drawn$bar[1L], "a.gen: training, step 7, 0 s of at most 1 min")
  expect_match(drawn$bar[2L], "step 7, [1-9] s of", fixed = FALSE)
  expect_length(drawn$bar, 2L)
})

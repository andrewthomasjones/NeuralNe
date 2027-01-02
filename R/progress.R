# Showing how far a run has come.

# A spinner with the time spent, for work with no steps to count, such as simulating one population.
# Returns the functions that call_python() takes: `wait`, several times a second, and `done`.
show_spinner <- function(text, frame = parent.frame(), dynamic = cli::is_dynamic_tty(), now = Sys.time) {
  state <- new.env()
  state$since <- now()
  if (dynamic) {
    state$bar <- cli::cli_progress_bar(
      format = "{cli::pb_spin} {cli::pb_extra$text}", total = NA, clear = TRUE, .envir = frame,
      extra = list(text = text)
    )
  }
  wait <- function() {
    if (dynamic) {
      spent <- as.numeric(difftime(now(), state$since, units = "secs"))
      shown <- paste0(text, ", ", as_duration(spent))
      cli::cli_progress_update(id = state$bar, extra = list(text = shown), .envir = frame)
    }
    return(invisible(NULL))
  }
  done <- function() {
    if (dynamic) {
      cli::cli_progress_done(id = state$bar)
    }
    return(invisible(NULL))
  }
  return(list(wait = wait, done = done))
}

# A bar, or in a log file a line for each stage. Returns the functions that call_python() takes: `event`
# for each event from Python, and `wait` several times a second, as events can be minutes apart.
# show_loss hides the validation loss when a model is only trained as a step towards an estimate.
show_progress <- function(max_time, frame = parent.frame(), dynamic = cli::is_dynamic_tty(), show_loss = TRUE) {
  state <- new.env()
  state$stage <- ""
  state$told <- FALSE
  state$elapsed <- 0.0
  state$loss <- NULL
  if (dynamic) {
    state$bar <- cli::cli_progress_bar(
      format = "{cli::pb_spin} {cli::pb_extra$text}", total = NA, clear = TRUE, .envir = frame,
      extra = list(text = "starting Python")
    )
  }
  wait <- function() {
    if (dynamic && !is.null(state$event)) {
      cli::cli_progress_update(id = state$bar, extra = list(text = as_progress(state, max_time)), .envir = frame)
    }
    return(invisible(NULL))
  }
  event <- function(event) {
    # An older neuralne, in the user's own Python, may not send the count.
    # Not before a data check, which may be of data for a model already trained.
    if (!state$told && event$stage != "checking") {
      state$told <- TRUE
      if (isTRUE(event$count > 1L)) {
        cli::cli_inform(c(i = "{event$count} estimates, each with a model of its own{each_up_to(max_time)}."))
      }
    }
    if (identical(event$available, FALSE) || !is.null(event$differs)) {
      # Sent once, before a model is fitted: no model in the cache could be used. Python logs
      # what the closest one differs in; the user only needs to know a new model is fitted.
      cli::cli_inform(c(i = "{event$label}: No available trained models. Fitting an NPE model..."))
    }
    stage <- paste(event$number, event$stage)
    if (event$stage == "trained" && !is.null(event$elapsed)) {
      # Python then gives the time of this run only, but the steps of those before it too.
      event$elapsed <- max(as.numeric(event$elapsed), state$elapsed)
    }
    if (stage != state$stage) {
      state$elapsed <- 0.0
      state$lowest <- Inf
      state$loss <- NULL
      state$stage <- stage
      state$since <- Sys.time()
      say_stage(event, dynamic, show_loss)
    }
    if (!is.null(event$elapsed)) {
      state$elapsed <- as.numeric(event$elapsed) # with the time before an interruption
      state$since <- Sys.time() - state$elapsed
    }
    if (!is.null(event$loss)) {
      # Of this run only, if it continues another. A loss can be NaN, which Python passes over too.
      state$lowest <- min(state$lowest, as.numeric(event$loss), na.rm = TRUE)
      state$loss <- as.numeric(event$loss)
    }
    state$show_loss <- show_loss
    state$event <- event
    return(wait())
  }
  return(list(event = event, wait = wait))
}

each_up_to <- function(max_time) {
  known <- is.numeric(max_time) && length(max_time) == 1L && is.finite(max_time)
  return(if (known) paste(", and up to", as_duration(max_time), "to fit it") else "")
}

# The lines that stay on the screen.
say_stage <- function(event, dynamic, show_loss = TRUE) {
  if (event$stage == "trained") {
    told <- paste0(
      "{event$label}: fitted an NPE model in {as_duration(event$elapsed)} ({event$done} steps",
      "{which_kept(event$loss, show_loss)})."
    )
    cli::cli_inform(c(v = told))
  } else if (!dynamic) {
    stage_name <- if (event$stage == "training") "fitting an NPE model" else event$stage
    cli::cli_inform(c(i = paste0(event$label, ": ", stage_name, ".")))
  }
  return(invisible(NULL))
}

# At the end Python gives the loss of the network it keeps. That can be a little above the lowest, as a
# later network must be better by more than 0.001 to replace it.
which_kept <- function(loss, show_loss = TRUE) {
  if (is.null(loss)) {
    return("")
  }
  return(if (show_loss) paste0("; kept the best network, loss ", as_loss(loss)) else "; kept the best network")
}

# What the bar says now. The name comes last, as a long one is cut off at the edge of the screen.
as_progress <- function(state, max_time) {
  event <- state$event
  place <- if (isTRUE(event$count > 1L)) paste0(" ", event$number, " of ", event$count)
  spent <- as.numeric(difftime(Sys.time(), state$since, units = "secs"))
  loss <- if (!is.null(event$loss)) as.numeric(event$loss) else state$loss
  show_loss <- !isFALSE(state$show_loss)
  detail <- switch(
    event$stage,
    checking = "",
    simulating = if (is.null(event$total)) "" else paste0(", batch ", event$done, " of ", event$total),
    training = paste0(
      ", step ", event$done, ", ", as_duration(spent),
      if (is.numeric(max_time) && is.finite(max_time)) paste(" of at most", as_duration(max_time)),
      if (show_loss && !is.null(loss)) {
        paste0(", current loss: ", as_loss(loss), ", lowest loss so far: ", as_loss(state$lowest))
      }
    ),
    trained = ", testing the model"
  )
  doing <- if (event$stage %in% c("checking", "simulating")) event$stage else "fitting an NPE model"
  if (event$stage == "simulating" && !is.null(event$data)) {
    doing <- paste("simulating", event$data, "data")
  }
  # The name is not needed during fitting, where the bar has the step; elsewhere it is shown.
  where <- if (event$stage %in% c("training", "trained") || !nzchar(event$label)) {
    ""
  } else {
    paste0(", file: ", event$label)
  }
  return(paste0(doing, place, detail, where))
}

# The loss as text. Python's is the mean of -log(density), often below 0, so it is shown without the log.
as_loss <- function(loss) {
  return(format(signif(exp(as.numeric(loss)), 3L)))
}

# Seconds as text, such as "1 h 5 min".
as_duration <- function(seconds) {
  seconds <- round(as.numeric(seconds))
  parts <- c(h = seconds %/% 3600.0, min = seconds %/% 60.0 %% 60.0, s = seconds %% 60.0)
  if (parts[["h"]] > 0.0) {
    parts[["s"]] <- 0.0
  }
  parts <- parts[parts > 0.0]
  return(if (length(parts)) paste(parts, names(parts), collapse = " ") else "0 s")
}

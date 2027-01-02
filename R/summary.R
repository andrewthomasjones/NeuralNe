# What there is to say about an estimate and its model beyond the numbers that print() shows.

#FIXME_AI
#' Summarise estimates of effective population size
#'
#' **AI-written draft, awaiting review.**
#' Puts what an estimate rests on beside it: the data used and left out, how
#' much of the posterior is outside the prior, and the model.
#'
#' @param object A result of [estimate_ne()].
#' @param x A result of `summary()`.
#' @param digits Significant digits to show.
#' @param ... Not used.
#' @return `summary()` returns a data frame of class `summary.ne_estimates`,
#'   with a row for each estimate. It has the columns of `object$estimates`,
#'   the shares `below_prior` and `above_prior` from `object$outside_prior`,
#'   and:
#'   - `individuals` and `generations`: for each sample, as text with commas
#'     between them
#'   - `loci`, `missing_rate`: the loci used, and the share of their genotypes
#'     that is missing
#'   - `individuals_dropped`, `loci_dropped`: how many were left out
#'   - `stop_reason`, `rmse`, `coverage_95`: of the model, as in [diagnostics()]
#'
#'   `print()` returns `x`, invisibly.
#' @examples
#' # A result that comes with the package
#' result <- readRDS(system.file("extdata", "estimates.rds", package = "NeuralNe"))
#' summary(result)
#' @export
summary.ne_estimates <- function(object, ...) {
  found <- cbind(object$estimates, object$outside_prior[c("below_prior", "above_prior")])
  rows <- lapply(seq_len(nrow(found)), function(i) {
    of_this <- function(table) table[same_estimate(table, found[i, ]), ]
    samples <- of_this(object$samples)
    return(data.frame(
      individuals = toString(samples$individuals),
      generations = if (anyNA(samples$generation)) NA_character_ else toString(samples$generation),
      loci = samples$loci[1L], missing_rate = samples$missing_rate[1L],
      individuals_dropped = nrow(of_this(object$dropped$individuals)),
      loci_dropped = nrow(of_this(object$dropped$loci))
    ))
  })
  models <- diagnostics(object)[c("stop_reason", "rmse", "coverage_95")]
  result <- cbind(found, do.call(rbind, rows), models)
  class(result) <- c("summary.ne_estimates", "data.frame")
  return(result)
}

# What summary() adds to the table of estimates.
summary_columns <- c(
  "individuals", "generations", "loci", "missing_rate", "individuals_dropped", "loci_dropped", "stop_reason", "rmse",
  "coverage_95"
)

# Which rows of a table of a result are of this estimate. The population is NA for samples over time.
same_estimate <- function(table, estimate) {
  return(table$dataset == estimate$dataset & table$population %in% estimate$population)
}

# A number of the scale of Ne, to a few digits.
as_shown <- function(value, digits = 3L) {
  return(as_plain(signif(value, digits), big.mark = ","))
}

as_percent <- function(share) {
  if (!is.na(share) && share > 0.0 && share < 0.001) {
    return("under 0.1 %")
  }
  shown <- signif(100.0 * share, 2L)
  if (isTRUE(share < 1.0 && shown >= 100.0)) {
    shown <- floor(1000.0 * share) / 10.0 # nearly all is not all
  }
  return(paste(as_plain(shown), "%"))
}

#' @rdname summary.ne_estimates
#' @export
print.summary.ne_estimates <- function(x, digits = 3L, ...) {
  if (!all(c("dataset", "estimate", "below_prior", "above_prior", summary_columns) %in% names(x))) {
    return(NextMethod()) # some of its columns, which are a data frame like any other
  }
  cat("Effective population size (Ne)\n")
  for (i in seq_len(nrow(x))) {
    each <- as.list(x[i, ])
    shown <- c("posterior median" = as_shown(each$estimate, digits))
    for (level in interval_levels(each)) {
      ends <- vapply(interval_ends(each, level), as_shown, character(1L), digits = digits)
      shown[paste(level, "% interval")] <- paste(ends, collapse = " to ")
    }
    if (visibly_outside_prior(each)) {
      shown["outside the prior"] <- paste(
        as_percent(each$below_prior), "below,", as_percent(each$above_prior), "above"
      )
    }
    shown["individuals"] <- paste0(each$individuals, " (", each$individuals_dropped, " left out)")
    if (!is.na(each$generations)) {
      shown["generations"] <- each$generations
    }
    shown["loci"] <- paste0(as_plain(each$loci), " (", each$loci_dropped, " left out)")
    shown["missing genotypes"] <- as_percent(each$missing_rate)
    shown["model"] <- paste0(
      "95 % intervals held the true Ne in ", as_percent(each$coverage_95), " of simulated data"
    )
    shown["fitting ended by"] <- each$stop_reason
    cat("\n", each$dataset, "\n", sep = "")
    cat(paste0("  ", format(paste0(names(shown), ":")), " ", shown), sep = "\n")
  }
  return(invisible(x))
}

#FIXME_AI
#' How well models were fitted
#'
#' **AI-written draft, awaiting review.**
#' Shows how the fitting of a model ended, and how accurate it is on simulated
#' data that it was not fitted on. This says how good the model is for data like
#' its simulations. Whether yours are like them is for [check_data()].
#'
#' The accuracy is measured on the posteriors as the network gives them, with
#' an estimate beyond the limits of the prior put at the limit for `rmse` and
#' `bias`. So for an Ne near a limit they differ from what estimates give.
#'
#' @param x A result of [estimate_ne()], a model, as from [load_ne_model()], or
#'   a list of models from [train_ne_model()].
#' @return A data frame with a row for each model:
#'   - `dataset`, `population`: the estimate it was used for, if `x` is a result
#'     of `estimate_ne()`
#'   - `stop_reason`: how fitting ended, in words: `"stopped improving"`,
#'     `"time limit"` or `"step limit"`. If it did not stop by itself, fitting
#'     longer may help.
#'   - `steps`, `minutes`: how long fitting took
#'   - `kept_step`: the step whose network was kept, the best on the validation
#'     data. `NA` with version 0.1.0a1 of the Python package, which doesn't say.
#'   - `lowest_loss`: the lowest `exp(loss)` on the validation data
#'   - `datasets`: how many were simulated to measure what follows
#'   - `rmse`, `bias`: of the estimate, on the scale of log10 Ne
#'   - `relative_bias`: harmonic mean of estimate / true Ne, minus 1
#'   - `coverage_90`, `coverage_95`, `coverage_99`: share of these intervals
#'     that hold the true Ne
#'   - `coverage_gap`: largest difference between the coverage and the level of
#'     an interval, over all levels, below 0 if intervals are too narrow
#'   - `coverage_gap_noise`: a scale to judge `coverage_gap` by, not a test. It
#'     is how large a gap at one level, chosen beforehand, stays by chance alone
#'     95 times in 100. The largest of all gaps goes beyond it more often, even
#'     for a sound model.
#'   - `directory`: the model's folder
#' @seealso [plot()][plot.ne_model()] of a model for its course of fitting.
#' @examples
#' # A result that comes with the package
#' result <- readRDS(system.file("extdata", "estimates.rds", package = "NeuralNe"))
#' diagnostics(result)
#' plot(result$models[[1]])
#' @export
diagnostics <- function(x) {
  models <- if (inherits(x, "ne_estimates")) x$models else if (inherits(x, "ne_model")) list(x) else x
  are_models <- is.list(models) && all(vapply(models, inherits, logical(1L), what = "ne_model"))
  if (!are_models || length(models) == 0L) {
    abort_neuralne(
      "invalid_input", "{.arg x} must be a result of {.fn estimate_ne} or {.fn train_ne_model}, or one of its models."
    )
  }
  out <- do.call(rbind, lapply(models, one_diagnosis))
  if (inherits(x, "ne_estimates")) {
    out <- cbind(x$estimates[c("dataset", "population")], out)
  }
  rownames(out) <- NULL
  return(out)
}

one_diagnosis <- function(model) {
  checks <- model$history
  has_history <- nrow(checks) > 0L
  return(data.frame(
    stop_reason = stop_reason_words(model$stop_reason), steps = if (has_history) max(checks$step) else 0.0,
    minutes = if (has_history) max(checks$elapsed) / 60.0 else 0.0,
    kept_step = if (is.null(model$kept_step)) NA_real_ else as.numeric(model$kept_step),
    lowest_loss = if (any(is.finite(checks$loss))) exp(min(checks$loss, na.rm = TRUE)) else NA_real_,
    as.list(model$calibration), directory = model$directory
  ))
}

# How fitting ended, in words for a table or a printed line.
stop_reason_words <- function(reason) {
  if (is.null(reason)) {
    return(NA_character_)
  }
  return(switch(reason, plateau = "stopped improving", max_time = "time limit", max_steps = "step limit", reason))
}

# The same as a sentence in a model's print.
stop_reason_sentence <- function(reason) {
  return(switch(
    reason,
    plateau = "stopped when the validation loss stopped improving",
    max_time = "stopped at the time limit",
    max_steps = "stopped at the step limit",
    paste0("stopped (", reason, ")")
  ))
}

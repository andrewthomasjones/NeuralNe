# The result of estimate_ne(): plain lists and data frames, so that it can be saved with saveRDS().

# value: what Python sends, a list with one element for each estimate.
new_ne_estimates <- function(value, call) {
  result <- list(
    estimates = bind(value, one_estimate),
    outside_prior = bind(value, one_outside),
    posteriors = bind(value, one_posterior),
    mixtures = bind(value, one_mixture),
    files = bind(value, estimate_files),
    samples = bind(value, estimate_samples),
    checks = bind_checks(value),
    dropped = list(individuals = bind(value, dropped_individuals), loci = bind(value, dropped_loci)),
    models = lapply(value, function(each) new_ne_model(each$model)),
    call = call
  )
  class(result) <- "ne_estimates"
  return(result)
}

# One data frame from what `rows` makes of each estimate, which says which estimate it is.
bind <- function(value, rows) {
  tables <- lapply(value, function(each) {
    found <- rows(each)
    about <- data.frame(dataset = each$label, population = as_numbers(list(each$population), integer(1L)))
    return(cbind(about[rep(1L, nrow(found)), ], found))
  })
  out <- do.call(rbind, tables)
  rownames(out) <- NULL
  return(out)
}

# The data check of every estimate, or NULL if it was not asked for.
bind_checks <- function(value) {
  if (all(vapply(value, function(each) is.null(each$checks), logical(1L)))) {
    return(NULL)
  }
  return(bind(value, function(each) as_check_table(each$checks)))
}

one_estimate <- function(each) {
  out <- data.frame(estimate = as_numbers(each$estimate))
  for (interval in each$intervals) {
    level <- format(100.0 * interval$level, digits = 10L)
    out[[paste0("lower_", level)]] <- as_numbers(interval$lower)
    out[[paste0("upper_", level)]] <- as_numbers(interval$upper)
  }
  return(out)
}

# The shares of each posterior below and above the prior's limits.
one_outside <- function(each) {
  beyond <- as_numbers(each$outside_prior)
  return(data.frame(below_prior = beyond[1L], above_prior = beyond[2L]))
}

one_posterior <- function(each) {
  return(data.frame(
    probability = as_numbers(each$percentiles$probability), ne = as_numbers(each$percentiles$ne)
  ))
}

# The posterior as the network gives it, a mixture on log10 Ne, not limited by the prior.
one_mixture <- function(each) {
  parts <- c(weight = "weights", mean = "means", sd = "sds")
  return(as.data.frame(lapply(parts, function(part) as_numbers(each$posterior[[part]]))))
}

estimate_files <- function(each) {
  return(data.frame(file = as.character(unlist(each$files))))
}

estimate_samples <- function(each) {
  sizes <- as_numbers(each$sample_sizes, integer(1L))
  times <- as_numbers(each$generations, integer(1L))
  return(data.frame(
    sample = seq_along(sizes), generation = if (length(times)) times else NA_integer_, individuals = sizes,
    loci = each$n_loci, missing_rate = as_numbers(each$missing_rate),
    missing_cutoff = as_numbers(each$missing_cutoff)
  ))
}

dropped_individuals <- function(each) {
  return(data.frame(
    sample = rep(seq_along(each$dropped), lengths(each$dropped)), individual = as.character(unlist(each$dropped))
  ))
}

dropped_loci <- function(each) {
  return(data.frame(locus = as.character(each$dropped_loci)))
}

new_ne_model <- function(model) {
  model$settings <- lapply(model$settings, function(value) if (is.list(value)) unlist(value) else value)
  model$calibration <- stats::setNames(as_numbers(model$calibration), names(model$calibration))
  model$history <- as.data.frame(lapply(model$history, as_numbers))
  class(model) <- "ne_model"
  return(model)
}

# Numbers from JSON, where infinity and NaN are strings and a missing value is NULL.
as_numbers <- function(values, kind = numeric(1L)) {
  convert <- if (is.integer(kind)) as.integer else as.numeric
  return(vapply(values, function(value) if (is.null(value)) convert(NA) else convert(value), kind, USE.NAMES = FALSE))
}

# A share of the posterior beyond the prior that is worth a word. Python warns from the same share.
visible_tail <- 0.01

# Which estimates have a visible part of the posterior outside the prior's limits.
visibly_outside_prior <- function(estimates) {
  return(pmax(estimates$below_prior, estimates$above_prior) >= visible_tail)
}

#FIXME_AI
#' Show or extract estimates of effective population size
#'
#' **AI-written draft, awaiting review.**
#' `print()` shows the estimates and their credible intervals. `as.data.frame()`
#' gives them as a data frame, with a row for each.
#'
#' @param x A result of [estimate_ne()].
#' @param digits Significant digits to show.
#' @param ... Not used.
#' @return `print()` returns `x`, invisibly. `as.data.frame()` returns the data
#'   frame `x$estimates`.
#' @name ne_estimates
NULL

#' @rdname ne_estimates
#' @export
print.ne_estimates <- function(x, digits = 3L, ...) {
  found <- x$estimates
  beyond <- visibly_outside_prior(x$outside_prior)
  shown <- found[setdiff(names(found), "population")] # `dataset` says which
  numbers <- vapply(shown, is.double, logical(1L))
  shown[numbers] <- lapply(shown[numbers], function(value) {
    return(format(signif(value, digits), big.mark = ",", scientific = FALSE))
  })
  cat("Effective population size (Ne): posterior median and credible interval\n\n")
  print(shown, row.names = FALSE)
  if (any(beyond)) {
    cat("\nPart of the posterior is outside the prior: ", toString(found$dataset[beyond]), "\n", sep = "")
  }
  if (!is.null(x$checks)) {
    cat(
      "\nData check: ", sum(x$checks$outside), " of ", nrow(x$checks),
      " statistics are outside the simulations (see `checks`, and ?check_data)\n", sep = ""
    )
  }
  return(invisible(x))
}

#' @rdname ne_estimates
#' @export
as.data.frame.ne_estimates <- function(x, ...) {
  return(x$estimates)
}

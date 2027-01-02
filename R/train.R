#FIXME_AI
#' Fit the NPE model that an estimate would use
#'
#' **AI-written draft, awaiting review.**
#' `train_ne_model()` fits the NPE model that [estimate_ne()] would use for
#' these data, without estimating. The model is kept, so a later
#' `estimate_ne()` with the same settings uses it at once. It can also be given
#' to `estimate_ne()` as `model`.
#'
#' @inheritParams estimate_ne
#' @return A list of fitted models, one for each population or, if
#'   `generations` is given, one in all. Each is a list of class `ne_model`: its
#'   `directory`, whether it was `reused`, the `settings` it was fitted for,
#'   its `calibration` on simulated data, the `history` of its fitting, the
#'   `kept_step`, whose network was kept as the best on the validation data, and
#'   the `stop_reason`. The progress shows `exp(loss)`.
#' @seealso [load_ne_model()] to get a model again later, and [check_data()] to
#'   compare the data with the simulations first.
#' @examplesIf NeuralNe:::has_neuralne()
#' file <- system.file("extdata", "simulated.gen", package = "NeuralNe")
#' \donttest{
#' # Far too short a fitting for real data, which takes some minutes or more
#' models <- train_ne_model(file, max_time = 5, cores = 1, cache_dir = tempfile())
#' estimate_ne(file, model = models)
#' }
#' @export
train_ne_model <- function(
  files, generations = NULL, prior = c(10.0, 2000.0), markers = "auto", sampling = "unknown",
  missing_cutoff = 0.5, missing_range = NULL, linkage = "unlinked", maf = NULL, min_sample_size = "exact",
  max_sims = "auto", founders = NULL, max_time = 3600.0, cores = 2L, seed = 0L, training = train_control(),
  cache = TRUE, cache_dir = NULL, verbose = getOption("NeuralNe.verbose", TRUE)
) {
  arguments <- as_arguments(mget(names(formals())))
  if (verbose) {
    advise_on_sampling(generations, sampling)
  }
  progress <- if (verbose) show_progress(max_time)
  value <- call_python("train_ne_model", arguments, on_progress = progress$event, on_wait = progress$wait)
  models <- lapply(value, new_ne_model)
  reused <- sum(vapply(models, function(each) isTRUE(each$reused), logical(1L)))
  if (verbose && reused > 0L) {
    cli::cli_inform(c(i = "{reused} of {length(models)} model{?s} {cli::qty(reused)}{?was/were} already fitted."))
  }
  return(models)
}

#FIXME_AI
#' Load a fitted model from its folder
#'
#' **AI-written draft, awaiting review.**
#' `load_ne_model()` gives a model fitted earlier, to look at with
#' [diagnostics()] or `plot()`, or to use again as the `model` of
#' [estimate_ne()].
#'
#' @param directory The model's folder: the `directory` of a model or of a row
#'   of [ne_cache_models()], or one copied from elsewhere.
#' @return A list of class `ne_model`, as [train_ne_model()] describes. It is
#'   always marked as `reused`.
#' @examplesIf NeuralNe:::has_neuralne()
#' # A small model that comes with the package, for its example data only
#' model <- load_ne_model(system.file("extdata", "model", package = "NeuralNe"))
#' model
#' diagnostics(model)
#' @export
load_ne_model <- function(directory) {
  if (!rlang::is_string(directory) || !nzchar(directory)) {
    abort_neuralne("invalid_input", "{.arg directory} must be the path of one folder.")
  }
  # In full, so that the model is still found if the working directory changes.
  folder <- normalizePath(path.expand(directory), mustWork = FALSE)
  return(new_ne_model(call_python("load_model", list(directory = folder))))
}

#' @export
print.ne_model <- function(x, ...) {
  asked <- x$settings
  sizes <- toString(asked$sample_sizes)
  # How long fitting ran, which can be longer than it took to reach the network that was kept.
  steps <- if (nrow(x$history)) max(x$history$step) else 0L
  cat("A model fitted to estimate Ne\n")
  shown <- c(
    markers = paste(asked$n_loci, as_marker_name(asked$markers)), "sample sizes" = sizes,
    generations = if (length(asked$generations)) toString(asked$generations),
    prior = paste(vapply(asked$prior, as_plain, character(1L), big.mark = ","), collapse = " to "),
    fitting = paste0(
      steps, " steps; ", stop_reason_sentence(x$stop_reason),
      if (!is.null(x$kept_step)) paste0("; kept the network of step ", x$kept_step)
    ),
    folder = x$directory
  )
  cat(paste0("  ", format(paste0(names(shown), ":")), " ", shown), sep = "\n")
  cat("  The best network is kept: a later check must improve the validation loss by more than 0.001 to replace it.\n")
  return(invisible(x))
}

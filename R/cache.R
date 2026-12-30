#FIXME_AI
#' Location of the NeuralNe cache
#'
#' **AI-written draft, awaiting review.**
#' Trained models, simulation pools and training checkpoints are kept in one
#' per-user cache directory so that a model trained once can be reused.
#' `ne_cache_dir()` reports where that directory is. It does not create it.
#'
#' The location follows [tools::R_user_dir()], so it can be moved by setting
#' the `R_USER_CACHE_DIR` environment variable.
#'
#' @return A length-one character vector: the path of the cache directory.
#' @examples
#' ne_cache_dir()
#' @export
ne_cache_dir <- function() {
  return(tools::R_user_dir("NeuralNe", which = "cache"))
}

#FIXME_AI
#' See and clear what NeuralNe keeps
#'
#' **AI-written draft, awaiting review.**
#' Trained models are kept until you delete them. Simulations and the state of
#' unfinished training only save time if a run is repeated, so they are kept
#' for 30 days after they were last written. So is everything, models too, that
#' was left by a version of NeuralNe whose files this one can't use. What is
#' older is deleted whenever [estimate_ne()] or [train_ne_model()] looks for a
#' model.
#'
#' `ne_cache_models()` lists the trained models. Those made by a version of
#' NeuralNe whose simulations or networks differ are left out, as they are not
#' used again. `ne_cache_size()` gives the disk space used, theirs included.
#' `ne_cache_clear()` deletes, without asking. Other files in the folder are
#' left alone. Don't use it while a model is being trained.
#'
#' @param cache_dir Folder for models and simulations: by default
#'   [ne_cache_dir()].
#' @param what What to delete: any of `"models"`, `"simulations"` and
#'   `"checkpoints"` (unfinished training).
#' @return `ne_cache_models()` returns a data frame with a row for each model,
#'   oldest first: its `directory`, when it was `created` (in UTC), what it was trained
#'   for, the `stop_reason` of its training, and its size in `bytes`. A setting
#'   with several values, such as `sample_sizes`, is text with commas between
#'   them. `ne_cache_size()` returns the bytes used by each kind, a named
#'   vector. `ne_cache_clear()` returns the bytes freed, invisibly.
#' @examplesIf NeuralNe:::has_neuralne()
#' ne_cache_size()
#' ne_cache_models()
#' @name ne_cache
NULL

#' @rdname ne_cache
#' @export
ne_cache_models <- function(cache_dir = NULL) {
  folder <- as_cache_dir(cache_dir)
  value <- call_python("cached_models", list(cache_dir = folder))
  numbers <- c("n_loci", "missing_rate", "seed", "bytes")
  columns <- lapply(stats::setNames(nm = names(value)), function(name) {
    return(if (name %in% numbers) as_numbers(value[[name]]) else vapply(value[[name]], as_one_text, character(1L)))
  })
  columns$created <- as.POSIXct(columns$created, format = "%Y-%m-%dT%H:%M:%S", tz = "UTC")
  return(as.data.frame(columns))
}

# A setting as text: several values with commas between them, and NA for one that doesn't apply.
as_one_text <- function(value) {
  return(if (length(value)) toString(vapply(value, as_plain, character(1L))) else NA_character_)
}

#' @rdname ne_cache
#' @export
ne_cache_size <- function(cache_dir = NULL) {
  folder <- as_cache_dir(cache_dir)
  value <- call_python("cache_size", list(cache_dir = folder))
  return(vapply(value, as.numeric, numeric(1L)))
}

#' @rdname ne_cache
#' @export
ne_cache_clear <- function(cache_dir = NULL, what = c("models", "simulations", "checkpoints")) {
  if (!is.character(what) || length(what) == 0L || anyNA(what)) {
    abort_neuralne("invalid_input", "{.arg what} must be the kinds of files to delete.")
  }
  folder <- as_cache_dir(cache_dir)
  freed <- as.numeric(call_python("clear_cache", list(cache_dir = folder, what = what)))
  return(invisible(freed))
}

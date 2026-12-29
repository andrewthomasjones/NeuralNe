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

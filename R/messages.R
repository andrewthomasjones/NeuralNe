# Errors and warnings: always through cli, with a class for each kind.

# Stop with an error of class `NeuralNe_error_<code>`. As in cli, the message is code: text that came
# from elsewhere goes through as_text() first.
abort_neuralne <- function(code, message, call = rlang::caller_env(), envir = parent.frame()) {
  classes <- c(paste0("NeuralNe_error_", code), "NeuralNe_error")
  return(cli::cli_abort(message, class = classes, call = call, .envir = envir, code = code))
}

# Another program's words, for a cli message, in which braces would be code.
as_text <- function(words) {
  return(gsub("([{}])", "\\1\\1", words))
}

# The same as lines under a message.
as_lines <- function(words) {
  return(stats::setNames(as_text(words), rep(" ", length(words))))
}

# A number as people write it, never as 1e+05. Text is left as it is.
as_plain <- function(value, ...) {
  return(if (is.numeric(value)) format(value, scientific = FALSE, digits = 15L, ...) else as.character(value))
}

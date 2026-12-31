# Where the Python that NeuralNe uses is. Nothing here starts it, so all of it is safe on CRAN.
#
# `install_neuralne()` gives each install a folder of its own under `python_home()`, as an environment
# holds absolute paths and can't be moved. `current.txt`, written last, names the one in use, so an
# install that was cut short is never used.

on_windows <- function() {
  return(.Platform$OS.type == "windows")
}

# The folder that holds every install.
python_home <- function() {
  given <- getOption("NeuralNe.python_home")
  if (!is.null(given)) {
    given <- path.expand(given)
    if (!grepl("^([A-Za-z]:)?[/\\\\]", given)) {
      # The install would be lost each time the working directory changed.
      abort_neuralne(
        "invalid_input", "{.code options(NeuralNe.python_home = )} must be a full path, not {.path {given}}."
      )
    }
    return(given)
  }
  # On Windows "data" is in the roaming profile, which may be copied over a network at each login.
  kind <- if (on_windows()) "cache" else "data"
  return(file.path(tools::R_user_dir("NeuralNe", which = kind), "python"))
}

# The Python of an install.
python_in <- function(folder) {
  return(file.path(folder, "env", if (on_windows()) file.path("Scripts", "python.exe") else file.path("bin", "python")))
}

# The folder of the install in use, or NULL.
current_install <- function(home = python_home()) {
  marker <- file.path(home, "current.txt")
  if (!file.exists(marker)) {
    return(NULL)
  }
  name <- readLines(marker, n = 1L, warn = FALSE)
  if (length(name) == 0L || !nzchar(name) || !file.exists(python_in(file.path(home, name)))) {
    return(NULL)
  }
  return(file.path(home, name))
}

# The install that a Python belongs to, or NULL if we did not make it. It may be one that was replaced,
# which another session started with or the user has named.
install_of <- function(python) {
  folder <- dirname(dirname(dirname(python)))
  return(if (identical(python_in(folder), python) && file.exists(file.path(folder, "used"))) folder)
}

# The Python to use, or NULL: the user's own if they name one, else the one `install_neuralne()` made.
find_python <- function(call = rlang::caller_env()) {
  own <- getOption("NeuralNe.python")
  if (!is.null(own)) {
    if (!rlang::is_string(own)) {
      abort_neuralne("invalid_input", "{.code options(NeuralNe.python = )} must be the path of one Python.", call)
    }
    return(path.expand(own))
  }
  folder <- current_install()
  return(if (!is.null(folder)) python_in(folder))
}

# The one guard for examples, tests and vignettes that need Python.
has_neuralne <- function(call = rlang::caller_env()) {
  python <- find_python(call)
  return(!is.null(python) && utils::file_test("-f", python)) # not the folder of an environment
}

own_python_hint <- c(
  i = "If your own Python already has {.pkg neuralne}, name it: {.code options(NeuralNe.python = \"path/to/python\")}."
)

# The Python to use. If there is none, offer to install it, or say how.
require_python <- function(call = rlang::caller_env()) {
  own <- getOption("NeuralNe.python")
  if (!is.null(own) && !has_neuralne(call)) {
    abort_neuralne(
      "no_python",
      c("There is no Python at {.path {own}}.", i = "It is named by {.code options(NeuralNe.python = )}."),
      call
    )
  }
  if (!has_neuralne(call)) {
    if (rlang::is_interactive()) {
      wanted <- what_to_install(call = call)
      check_system(call = call)
      cli::cli_inform(c("NeuralNe needs its Python package, which is not installed yet.", own_python_hint))
      if (ask_to_install(gpu = FALSE)) {
        install(wanted, call = call)
        return(find_python()) # written as start_python() will look for it, unlike what install() returns
      }
    }
    abort_neuralne(
      "no_python",
      c(
        "NeuralNe needs its Python package, which is not installed.",
        i = "Run {.run NeuralNe::install_neuralne()}.",
        own_python_hint
      ),
      call
    )
  }
  return(find_python())
}

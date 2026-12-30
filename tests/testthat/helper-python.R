# Use the stand-in for Python in fixtures/stand-in.R.
local_stand_in <- function(frame = parent.frame()) {
  rscript <- file.path(R.home("bin"), if (on_windows()) "Rscript.exe" else "Rscript")
  script <- normalizePath(testthat::test_path("fixtures", "stand-in.R"), winslash = "/")
  # A new R may not have the library that jsonlite is in.
  withr::local_envvar(R_LIBS = dirname(system.file(package = "jsonlite")), .local_envir = frame)
  withr::local_options(NeuralNe.python = rscript, .local_envir = frame)
  testthat::local_mocked_bindings(python_command = function(python, ours) c(python, "--vanilla", script), .env = frame)
  return(invisible(NULL))
}

# An empty folder for installs, and no Python named by the user.
local_home <- function(frame = parent.frame()) {
  home <- withr::local_tempdir(.local_envir = frame)
  home <- normalizePath(home, winslash = "/")
  withr::local_options(NeuralNe.python_home = home, NeuralNe.python = NULL, .local_envir = frame)
  return(home)
}

# What an install leaves, without a Python that works.
fake_install <- function(home, name, current = FALSE, days_old = 0L) {
  folder <- file.path(home, name)
  dir.create(dirname(python_in(folder)), recursive = TRUE)
  file.create(python_in(folder))
  mark_used(folder)
  Sys.setFileTime(file.path(folder, "used"), Sys.time() - days_old * 86400L)
  if (current) {
    writeLines(name, file.path(home, "current.txt"))
  }
  return(folder)
}

# What a function asked of Python, by the names of the arguments: `code` calls it with the stand-in.
request_of <- function(code) {
  copy <- withr::local_tempfile()
  withr::with_envvar(c(STAND_IN_REQUEST = copy), code)
  return(jsonlite::fromJSON(copy, simplifyVector = FALSE)$arguments)
}

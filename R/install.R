# The release of the Python package on PyPI that this version of NeuralNe was tested with.
python_release <- "0.1.0a2"

python_version <- "3.13"
uv_release <- "uv==0.14.0"

# Installed files go up to 152 characters below an install's folder, and Windows allows 260 in all.
longest_windows_home <- 88L

# An install is left alone for this long after it was last marked as in use. A run marks its own every hour.
in_use_days <- 1L
mark_every <- 3600L # seconds

#FIXME_AI
#' Install the Python package that NeuralNe uses
#'
#' **AI-written draft, awaiting review.**
#' NeuralNe does its computing with the 'neuralne' 'Python' package.
#' `install_neuralne()` installs it, with a 'Python' of its own, in a folder
#' that only NeuralNe uses: no other 'Python' on the computer is changed.
#' Nothing is ever installed without asking.
#'
#' Run it again to update. The new install is tested before it replaces the
#' old one, so if it fails the old one still works.
#'
#' @section Where it goes:
#' The folder is under [tools::R_user_dir()]. To use another one, set
#' `options(NeuralNe.python_home = "folder")` before installing and in every
#' session, for example in `.Rprofile`. Choose a new or empty folder. To remove
#' what was installed, delete the folder.
#'
#' The installer, 'uv', is found or downloaded by the reticulate package. That
#' package keeps it, and a 'Python' to run it with, in a cache of its own.
#'
#' @section Using your own Python:
#' Install 'neuralne' there with `pip install neuralne`, then set
#' `options(NeuralNe.python = "path/to/python")`. The same goes for one that
#' already has 'neuralne'. That 'Python' is only run, never changed, and is used
#' instead of any that `install_neuralne()` made for as long as the option is
#' set. If its 'neuralne' is too old or too new for this version of NeuralNe,
#' an error says which to update.
#'
#' @param version Version of 'neuralne' to install, such as `"1.0.0"`, or the
#'   path of a copy of it (a folder or a wheel). By default the version that
#'   this version of NeuralNe was tested with.
#' @param packages Specific versions of the packages that 'neuralne' needs,
#'   such as `"torch==2.9.1"`. For any not named, the newest release that suits
#'   is used, leaving out those less than a week old, as a faulty release is
#'   usually withdrawn within days.
#' @param gpu Install 'PyTorch' with support for NVIDIA graphics cards? It is
#'   a much larger download, and only matters on Linux and Windows.
#' @param ask Ask before downloading? Must be `FALSE` in a script, as a sign
#'   that the download is wanted.
#' @param verbose Show each step?
#' @return The path of the installed 'Python', invisibly, or `NULL` if the
#'   answer was no.
#' @examples
#' # Asks first, and does nothing in a script
#' if (interactive()) {
#'   install_neuralne()
#' }
#' @export
install_neuralne <- function(
  version = NULL, packages = NULL, gpu = FALSE, ask = TRUE, verbose = getOption("NeuralNe.verbose", TRUE)
) {
  if (!rlang::is_bool(gpu)) {
    abort_neuralne("invalid_input", "{.arg gpu} must be `TRUE` or `FALSE`.")
  }
  if (!rlang::is_bool(ask)) {
    abort_neuralne("invalid_input", "{.arg ask} must be `TRUE` or `FALSE`.")
  }
  if (!rlang::is_bool(verbose)) {
    abort_neuralne("invalid_input", "{.arg verbose} must be `TRUE` or `FALSE`.")
  }
  if (ask && !rlang::is_interactive()) {
    abort_neuralne("invalid_input", c(
      "{.fn install_neuralne} asks before it downloads, and nobody can answer here.",
      i = "To install without being asked, use {.code install_neuralne(ask = FALSE)}."
    ))
  }
  # Mistakes are found before the question, not after a yes.
  wanted <- what_to_install(version, packages)
  check_system()
  if (ask && !ask_to_install(gpu)) {
    cli::cli_inform("Nothing was installed.")
    return(invisible(NULL))
  }
  return(invisible(install(wanted, gpu, verbose)))
}

# What to give pip for 'neuralne' itself and any other packages named.
what_to_install <- function(version = NULL, packages = NULL, call = rlang::caller_env()) {
  if (is.null(version)) {
    version <- python_release
  }
  if (!rlang::is_string(version) || !nzchar(version)) {
    abort_neuralne("invalid_input", "{.arg version} must be one version number or path.", call = call)
  }
  if (grepl("^[0-9][0-9A-Za-z.+!]*$", version)) {
    neuralne <- paste0("neuralne==", version)
  } else if (file.exists(version)) {
    neuralne <- normalizePath(version, winslash = "/")
  } else {
    abort_neuralne("invalid_input", "{.arg version} is neither a version number nor a file: {.val {version}}.", call)
  }
  if (!is.null(packages) && !(is.character(packages) && !anyNA(packages))) {
    abort_neuralne("invalid_input", "{.arg packages} must be text, such as {.val torch==2.9.1}.", call = call)
  }
  named <- grepl("^[A-Za-z0-9][A-Za-z0-9._-]*(\\[[A-Za-z0-9,._-]+\\])? *(==|>=|<=|~=|!=|<|>)[^;@]+$", packages)
  if (!all(named)) {
    abort_neuralne("invalid_input", c(
      "{.arg packages} must give versions, such as {.val torch==2.9.1}.",
      x = "This is not one: {.val {packages[!named][1L]}}."
    ), call)
  }
  return(list(neuralne = neuralne, packages = packages))
}

# Stop early on systems for which PyTorch has no files to install.
check_system <- function(
  system = Sys.info()[["sysname"]], machine = Sys.info()[["machine"]], os = R.version[["os"]],
  home = python_home(), call = rlang::caller_env()
) {
  if (system == "Darwin" && machine == "x86_64") {
    abort_neuralne("install", c(
      "NeuralNe can't be installed on a Mac with an Intel processor: PyTorch no longer supports them.",
      i = "If this Mac has an Apple processor, install the version of R made for it."
    ), call = call)
  }
  if (grepl("musl", os, fixed = TRUE)) {
    abort_neuralne(
      "install", "NeuralNe can't be installed on Linux with musl, such as Alpine: PyTorch does not support it.", call
    )
  }
  if (system == "Windows" && nchar(home) > longest_windows_home) {
    abort_neuralne("install", c(
      "The path of the folder to install in is too long for Windows: {.path {home}}.",
      i = "Set {.code options(NeuralNe.python_home = )} to one of at most {longest_windows_home} characters."
    ), call = call)
  }
  return(invisible(NULL))
}

# About how much is downloaded and kept, in MB, as measured in dev/bench.
install_size <- function(gpu, system = Sys.info()[["sysname"]]) {
  if (gpu && system != "Darwin") {
    return(c(download = 3500L, disk = 6000L))
  }
  size <- switch(
    system,
    Darwin = c(download = 230L, disk = 1000L),
    Windows = c(download = 260L, disk = 950L),
    c(download = 380L, disk = 1300L)
  )
  return(size)
}

ask_to_install <- function(gpu) {
  cli::cli_inform(c(
    i = paste(
      "This downloads about {install_size(gpu)[['download']]} MB: Python, PyTorch, neuralne",
      "and its dependencies (msprime, numpy, pandas, platformdirs, scipy, tskit), and will",
      "take up about {install_size(gpu)[['disk']]} MB of disk space once installed, in",
      "{.path {python_home()}}."
    )
  ))
  return(utils::menu(c("Yes", "No"), title = "Install it now?") == 1L)
}

# Install into a new folder, test it, then switch to it. Returns its Python.
install <- function(
  wanted, gpu = FALSE, verbose = getOption("NeuralNe.verbose", TRUE), call = rlang::caller_env()
) {
  check_system(call = call)
  home <- python_home()
  folder <- file.path(home, basename(tempfile("ne-")))
  if (!dir.create(folder, recursive = TRUE, showWarnings = FALSE)) {
    abort_neuralne("install", "Can't write in {.path {home}}.", call = call)
  }
  home <- normalizePath(home, winslash = "/")
  folder <- normalizePath(folder, winslash = "/")
  done <- FALSE
  on.exit(if (!done) remove_install(folder), add = TRUE)
  check_space(home, install_size(gpu)[["disk"]], call)
  mark_used(folder)

  base <- file.path(folder, "python")
  python <- python_in(folder)
  if (verbose) cli::cli_progress_step("Downloading Python {python_version}")
  run_uv(
    c(
      "python", "install", python_version, "--install-dir", shQuote(base), "--no-bin",
      if (on_windows()) "--no-registry"
    ),
    folder, call
  )
  # Named in full: left to choose, uv could take a Python that is not ours and may go away.
  # Not with Sys.glob(), to which brackets in the path of the folder would be a pattern.
  program <- if (on_windows()) "python.exe" else file.path("bin", paste0("python", python_version))
  found <- file.path(list.files(base, pattern = "^cpython-", full.names = TRUE), program)
  found <- found[file.exists(found)]
  if (length(found) == 0L) {
    abort_neuralne("install", "The downloaded Python is not where it should be, in {.path {base}}.", call)
  }
  run_uv(c("venv", "--python", shQuote(found[1L]), shQuote(file.path(folder, "env"))), folder, call)
  if (verbose) cli::cli_progress_step("Downloading and installing neuralne and PyTorch: this can take several minutes")
  run_uv(pip_arguments(wanted, python, gpu), folder, call)
  if (verbose) cli::cli_progress_step("Testing the install")
  test_install(python, call)

  # Renamed into place, so that another session never reads a half-written name.
  draft <- file.path(folder, "current.txt")
  writeLines(basename(folder), draft)
  if (!file.rename(draft, file.path(home, "current.txt"))) {
    abort_neuralne("install", "Can't write in {.path {home}}.", call = call)
  }
  done <- TRUE
  unlink(file.path(folder, "downloads"), recursive = TRUE)
  remove_old_installs(home, verbose)
  if (verbose) cli::cli_progress_done()
  return(python)
}

# pip's arguments, through uv.
pip_arguments <- function(wanted, python, gpu) {
  chosen <- c("neuralne", sub("[^A-Za-z0-9._-].*$", "", wanted$packages))
  # The week's wait is for versions nobody chose.
  exempt <- c(rbind("--exclude-newer-package", paste0(chosen, "=2100-01-01")))
  return(c(
    "pip", "install", "--python", shQuote(python), "--torch-backend", if (gpu) "auto" else "cpu",
    "--compile-bytecode", "--exclude-newer", shQuote("7 days"), exempt,
    shQuote(c(wanted$neuralne, wanted$packages))
  ))
}

# Run uv, which reticulate finds or fetches. Python is not started in this session.
run_uv <- function(arguments, folder, call) {
  mark_used(folder) # again before each step, in case the computer slept during the last
  # From a neutral folder, or uv would follow the settings of a project the user happens to be in.
  # Settings for mirrors and proxies are kept, those that would change what is installed are not.
  withr::local_dir(folder)
  unset <- c(
    "UV_PYTHON", "UV_PYTHON_PREFERENCE", "UV_TORCH_BACKEND", "UV_PROJECT", "UV_PROJECT_ENVIRONMENT",
    "UV_EXCLUDE_NEWER", "UV_SYSTEM_PYTHON", "UV_PRERELEASE", "UV_RESOLUTION", "PYTHONPATH", "PYTHONHOME"
  )
  withr::local_envvar(stats::setNames(rep(NA_character_, length(unset)), unset))
  out <- tryCatch(
    suppressWarnings(reticulate::uv_run_tool(
      "uv", c(arguments, "--cache-dir", shQuote(file.path(folder, "downloads"))),
      from = uv_release, python_version = python_version, stdout = TRUE, stderr = TRUE
    )),
    # Such as when uv itself can't be downloaded.
    error = function(problem) {
      said <- conditionMessage(problem)
      attr(said, "status") <- 1L
      return(said)
    }
  )
  status <- attr(out, "status")
  if (!is.null(status) && status != 0L) {
    said <- utils::tail(cli::ansi_strip(out[nzchar(out)]), 8L)
    abort_neuralne("install", c(
      "The install failed. An earlier install, if there is one, still works.",
      i = "Check the internet connection, then try again. The installer said:",
      as_lines(said)
    ), call = call)
  }
  return(invisible(out))
}

check_space <- function(home, needed, call) {
  free <- tryCatch(ps::ps_disk_usage(home)$available / 1000000.0, error = function(e) Inf) # not known: carry on
  if (free < needed) {
    abort_neuralne(
      "install",
      c(
        "There is too little disk space in {.path {home}}.",
        x = "About {round(needed)} MB is needed, and {round(free)} MB is free."
      ),
      call
    )
  }
  return(invisible(NULL))
}

# Python code that fails if the packages with compiled parts can't be loaded, whatever is installed.
python_sums <- "import torch, msprime; assert float((torch.eye(3) @ torch.eye(3)).sum()) == 3"

# Check that the new Python works, and that it and this package understand each other.
test_install <- function(python, call) {
  for (arguments in list(c("-c", python_sums), c("-m", "neuralne", "--version"))) {
    out <- run_python(python, arguments, ours = TRUE)
    if (!identical(out$status, 0L)) {
      said <- last_line(out$stderr)
      abort_neuralne("install", c("The new install does not work, so it was removed.", as_lines(said)), call = call)
    }
  }
  if (!speaks_our_format(out$stdout)) {
    abort_neuralne("install", c(
      "This version of {.pkg neuralne} does not work with this version of NeuralNe, so it was removed.",
      i = "Update NeuralNe, or leave out {.arg version}."
    ), call = call)
  }
  return(invisible(NULL))
}

# Note that an install is in use, so that another session does not remove it.
mark_used <- function(folder) {
  # An install shared by several people may be one that this user can't write to.
  suppressWarnings(try(writeLines(format(Sys.time()), file.path(folder, "used")), silent = TRUE))
  return(invisible(NULL))
}

# What to do while waiting for a run: `on_wait`, and keep the mark of its install fresh, as a run can
# take days. `folder` is the install it started with: another session may have made a new one since.
while_in_use <- function(folder, on_wait = NULL) {
  if (is.null(folder)) {
    return(on_wait) # the user's own Python
  }
  last <- new.env()
  last$marked <- Sys.time()
  return(function() {
    if (difftime(Sys.time(), last$marked, units = "secs") >= mark_every) {
      mark_used(folder)
      last$marked <- Sys.time()
    }
    if (!is.null(on_wait)) on_wait()
    return(invisible(NULL))
  })
}

# Remove installs that were replaced or cut short, unless a session may still be using one. The
# user chooses the home, which may hold other things: only a folder with our name and mark is ours.
remove_old_installs <- function(home, verbose = getOption("NeuralNe.verbose", TRUE)) {
  folders <- list.files(home, pattern = "^ne-[0-9a-f]+$", full.names = TRUE)
  # Not those of another user, which would be tried in vain each time Python starts, nor links, which
  # may lead anywhere.
  ours <- file.exists(file.path(folders, "used")) & file.access(folders, 2L) == 0L & !nzchar(Sys.readlink(folders))
  folders <- folders[ours]
  used <- file.mtime(file.path(folders, "used"))
  old <- difftime(Sys.time(), used, units = "days") > in_use_days
  old <- folders[old & basename(folders) != basename(current_install(home))]
  if (length(old) > 0L && isTRUE(verbose)) {
    cli::cli_inform("Removing {length(old)} old install{?s} of the Python package, to free disk space.")
  }
  for (folder in old) {
    remove_install(folder)
  }
  return(invisible(NULL))
}

# The mark goes last: Windows can't delete a program that is running, and without its mark what is
# left would never be removed.
remove_install <- function(folder) {
  contents <- function() setdiff(list.files(folder, all.files = TRUE, no.. = TRUE), "used")
  unlink(file.path(folder, contents()), recursive = TRUE)
  if (length(contents()) == 0L) {
    unlink(folder, recursive = TRUE)
  }
  return(invisible(NULL))
}

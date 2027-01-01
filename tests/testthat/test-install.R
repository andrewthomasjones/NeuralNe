# Stand in for uv: note the arguments, and make the files that it would.
local_uv <- function(status = 0L, frame = parent.frame()) {
  calls <- new.env()
  calls$all <- list()
  testthat::local_mocked_bindings(uv_run_tool = function(tool, args, ...) {
    calls$all[[length(calls$all) + 1L]] <- args
    calls$folder <- getwd()
    calls$settings <- Sys.getenv(c("UV_TORCH_BACKEND", "UV_DEFAULT_INDEX"), NA)
    if (args[1L] == "python") {
      folder <- file.path(getwd(), "python", "cpython-3.13.9-here")
      program <- if (on_windows()) file.path(folder, "python.exe") else file.path(folder, "bin", "python3.13")
      dir.create(dirname(program), recursive = TRUE)
      file.create(program)
    }
    if (args[1L] == "venv") {
      dir.create(dirname(python_in(getwd())), recursive = TRUE)
      file.create(python_in(getwd()))
    }
    out <- c("", "no {route} to host")
    attr(out, "status") <- if (status) status
    return(out)
  }, .package = "reticulate", .env = frame)
  return(calls)
}

test_that("a script must say that it wants the download", {
  rlang::local_interactive(FALSE)
  expect_error(install_neuralne(), "ask = FALSE", class = "NeuralNe_error_invalid_input")
  expect_error(install_neuralne(ask = NA), "ask", class = "NeuralNe_error_invalid_input")
  expect_error(install_neuralne(gpu = "yes"), "gpu", class = "NeuralNe_error_invalid_input")
})

test_that("nothing is installed after a no", {
  home <- local_home()
  rlang::local_interactive(TRUE)
  uv <- local_uv()
  local_mocked_bindings(check_system = function(...) NULL)
  local_mocked_bindings(menu = function(...) 2L, .package = "utils")
  local_mocked_bindings(python_home = function() "HOME", install_size = function(...) c(download = 230L, disk = 1000L))
  expect_snapshot(install_neuralne("1.0.0"))
  expect_length(uv$all, 0L)
  expect_length(list.files(home), 0L)
})

test_that("versions and paths are told apart, and mistakes refused", {
  expect_identical(what_to_install()$neuralne, "neuralne==0.1.0a3")
  expect_identical(what_to_install("1.0.0rc1")$neuralne, "neuralne==1.0.0rc1")
  folder <- withr::local_tempdir()
  expect_identical(what_to_install(folder)$neuralne, normalizePath(folder, winslash = "/"))
  expect_error(what_to_install("no such folder"), "neither", class = "NeuralNe_error_invalid_input")
  expect_error(what_to_install(1L), "version", class = "NeuralNe_error_invalid_input")
  good <- c("torch==2.9.1", "numpy>=2,<3")
  expect_identical(what_to_install("1.0.0", good)$packages, good)
  for (bad in list("torch", "--index-url=x", "x @ https://a.b", 3L, NA_character_)) {
    expect_error(what_to_install("1.0.0", bad), "packages", class = "NeuralNe_error_invalid_input")
  }
})

test_that("systems without PyTorch are refused", {
  ok <- list(system = "Linux", machine = "x86_64", os = "linux-gnu", home = "/home")
  try_with <- function(...) do.call(check_system, utils::modifyList(ok, list(...)))
  expect_null(try_with())
  expect_null(try_with(system = "Darwin", machine = "arm64"))
  expect_error(try_with(system = "Darwin"), "Intel", class = "NeuralNe_error_install")
  expect_error(try_with(os = "linux-musl"), "musl", class = "NeuralNe_error_install")
  expect_null(try_with(system = "Windows", home = strrep("a", 88L)))
  expect_error(try_with(system = "Windows", home = strrep("a", 89L)), "too long", class = "NeuralNe_error_install")
})

test_that("only versions that were named may be less than a week old", {
  arguments <- pip_arguments(list(neuralne = "neuralne==1.0.0", packages = "torch==2.9.1"), "py", FALSE)
  expect_identical(arguments, c(
    "pip", "install", "--python", shQuote("py"), "--torch-backend", "cpu", "--compile-bytecode",
    "--exclude-newer", shQuote("7 days"), "--exclude-newer-package", "neuralne=2100-01-01",
    "--exclude-newer-package", "torch=2100-01-01", shQuote("neuralne==1.0.0"), shQuote("torch==2.9.1")
  ))
  gpu <- pip_arguments(list(neuralne = "neuralne==1.0.0", packages = NULL), "py", TRUE)
  expect_identical(gpu[6L], "auto")
  expect_identical(sum(gpu == "--exclude-newer-package"), 1L)
})

test_that("a new install replaces the old one only once it has been tested", {
  # Brackets, as in some folders on Windows, would be a pattern to Sys.glob().
  home <- file.path(local_home(), "Documents [work]")
  dir.create(home)
  withr::local_options(NeuralNe.python_home = home)
  withr::local_envvar(UV_TORCH_BACKEND = "cu126", UV_DEFAULT_INDEX = "https://mirror.example")
  old <- fake_install(home, "ne-1", current = TRUE)
  uv <- local_uv()
  works <- FALSE
  local_mocked_bindings(
    check_system = function(...) NULL, check_space = function(...) NULL,
    test_install = function(python, call) if (!works) abort_neuralne("install", "broken", call)
  )
  expect_error(suppressMessages(install_neuralne("1.0.0", ask = FALSE)), "broken")
  expect_identical(find_python(), python_in(old))
  expect_setequal(list.files(home), c("current.txt", "ne-1"))

  works <- TRUE
  python <- suppressMessages(install_neuralne("1.0.0", ask = FALSE))
  expect_identical(find_python(), python)
  expect_identical(python, python_in(uv$folder))
  expect_identical(unname(uv$settings), c(NA, "https://mirror.example"))
  expect_true(dir.exists(old)) # used just now, perhaps by another session
  expect_identical(vapply(utils::tail(uv$all, 3L), `[[`, "", 1L), c("python", "venv", "pip"))
})

test_that("a failed download is an error with the installer's own words, and leaves nothing", {
  home <- local_home()
  local_uv(status = 2L)
  local_mocked_bindings(check_system = function(...) NULL, check_space = function(...) NULL)
  error <- expect_error(
    suppressMessages(install_neuralne("1.0.0", ask = FALSE)), class = "NeuralNe_error_install"
  )
  expect_match(conditionMessage(error), "no {route} to host", fixed = TRUE)
  expect_length(list.files(home), 0L)
})

test_that("the installer's not starting is an error of the same kind", {
  local_home()
  local_mocked_bindings(check_system = function(...) NULL, check_space = function(...) NULL)
  local_mocked_bindings(uv_run_tool = function(...) stop("premature EOF", call. = FALSE), .package = "reticulate")
  expect_error(
    install_neuralne("1.0.0", ask = FALSE, verbose = FALSE), "premature EOF", class = "NeuralNe_error_install"
  )
})

test_that("the steps are shown unless verbose is FALSE", {
  local_home()
  local_uv()
  local_mocked_bindings(
    check_system = function(...) NULL, check_space = function(...) NULL, test_install = function(...) NULL
  )
  expect_message(install_neuralne("1.0.0", ask = FALSE), "Testing the install")
  expect_no_message(install_neuralne("1.0.0", ask = FALSE, verbose = FALSE))
  withr::local_options(NeuralNe.verbose = FALSE)
  expect_no_message(install_neuralne("1.0.0", ask = FALSE))
  expect_error(install_neuralne(verbose = NA), "verbose", class = "NeuralNe_error_invalid_input")
})

test_that("the system and the disk space are checked before anything is downloaded", {
  home <- local_home()
  rlang::local_interactive(TRUE)
  uv <- local_uv()
  local_mocked_bindings(
    ask_to_install = function(gpu) stop("asked", call. = FALSE),
    check_system = function(...) stop("no PyTorch here", call. = FALSE)
  )
  expect_error(install_neuralne("1.0.0"), "no PyTorch here")
  local_mocked_bindings(check_system = function(...) NULL)
  local_mocked_bindings(ps_disk_usage = function(...) list(available = 0.0), .package = "ps")
  expect_error(install_neuralne("1.0.0", ask = FALSE), "too little disk space", class = "NeuralNe_error_install")
  expect_length(uv$all, 0L)
  expect_length(list.files(home), 0L)
})

test_that("too little disk space is an error", {
  local_mocked_bindings(ps_disk_usage = function(...) list(available = 500000000.0), .package = "ps")
  expect_null(check_space(tempdir(), 499.0, NULL))
  expect_error(check_space(tempdir(), 501.0, NULL), "500 MB is free", class = "NeuralNe_error_install")
})

test_that("old installs are removed, unless current or used in the last day", {
  home <- local_home()
  withr::local_options(NeuralNe.verbose = FALSE)
  fake_install(home, "ne-1", days_old = 3.0)
  fake_install(home, "ne-2", days_old = 0.5)
  fake_install(home, "ne-3", current = TRUE, days_old = 3.0)
  # Each has our kind of name or our mark, but not both.
  mine <- c("i386", "ne-2024", "backup")
  for (name in mine) {
    dir.create(file.path(home, name))
    Sys.setFileTime(file.path(home, name), Sys.time() - 3.0 * 86400.0)
  }
  file.create(file.path(home, "backup", "used"))
  Sys.setFileTime(file.path(home, "backup", "used"), Sys.time() - 3.0 * 86400.0)
  remove_old_installs(home)
  expect_setequal(list.files(home), c("current.txt", "ne-2", "ne-3", mine))
})

test_that("old installs that belong to another user, and links, are left alone", {
  skip_on_os("windows")
  skip_if(Sys.info()[["effective_user"]] == "root", "root can write anywhere")
  home <- local_home()
  fake_install(home, "ne-1", current = TRUE)
  theirs <- fake_install(home, "ne-2", days_old = 3.0)
  Sys.chmod(theirs, "500")
  withr::defer(Sys.chmod(theirs, "700"))
  elsewhere <- fake_install(withr::local_tempdir(), "ne-3", days_old = 3.0)
  file.symlink(elsewhere, file.path(home, "ne-3"))
  expect_no_message(remove_old_installs(home))
  expect_true(file.exists(python_in(theirs)))
  expect_true(file.exists(python_in(elsewhere)))
})

test_that("removing old installs is said, unless NeuralNe is to be quiet", {
  home <- local_home()
  fake_install(home, "ne-1", current = TRUE)
  fake_install(home, "ne-2", days_old = 3.0)
  withr::local_options(NeuralNe.verbose = TRUE)
  expect_message(remove_old_installs(home), "Removing 1 old install of the Python package")
  fake_install(home, "ne-3", days_old = 3.0)
  expect_no_message(remove_old_installs(home, verbose = FALSE))
  expect_setequal(list.files(home), c("current.txt", "ne-1"))
})

test_that("Python starts from an install without its mark, which is written again", {
  home <- local_home()
  local_stand_in()
  rscript <- getOption("NeuralNe.python")
  script <- normalizePath(test_path("fixtures", "stand-in.R"), winslash = "/")
  local_mocked_bindings(python_command = function(python, ours) c(rscript, "--vanilla", script))
  # As in the default home on Windows, whose path holds other slashes than R writes.
  if (on_windows()) home <- normalizePath(home, winslash = "\\")
  withr::local_options(NeuralNe.python = NULL, NeuralNe.python_home = home)
  mark <- file.path(fake_install(home, "ne-1", current = TRUE), "used")
  file.remove(mark)
  expect_type(call_python("echo", list(x = 1L)), "list")
  expect_true(file.exists(mark))
})

test_that("each step of an install marks it as in use", {
  folder <- fake_install(local_home(), "ne-1", days_old = 3.0)
  local_mocked_bindings(uv_run_tool = function(...) character(), .package = "reticulate")
  run_uv("--version", folder, NULL)
  expect_lt(as.numeric(difftime(Sys.time(), file.mtime(file.path(folder, "used")), units = "hours")), 1.0)
})

test_that("an install that can't be removed whole keeps its mark, to be tried again", {
  skip_on_os("windows")
  skip_if(Sys.info()[["effective_user"]] == "root", "root can delete anything")
  folder <- fake_install(local_home(), "ne-1")
  locked <- dirname(python_in(folder))
  Sys.chmod(locked, "500")
  remove_install(folder)
  expect_true(file.exists(file.path(folder, "used")))
  Sys.chmod(locked, "700")
  remove_install(folder)
  expect_false(dir.exists(folder))
})

test_that("a new install must run, and use this package's message format", {
  out <- list(status = 0L, stdout = "neuralne 1.0.0 (message format 1)\n", stderr = "")
  tried <- new.env()
  local_mocked_bindings(run = function(command, args, ...) {
    tried$all <- c(tried$all, args)
    return(out)
  }, .package = "processx")
  expect_null(test_install("py", NULL))
  expect_match(paste(tried$all, collapse = " "), "import torch.*neuralne --version")
  out$stdout <- "neuralne 1.0.0 (message format 2)\n"
  expect_error(test_install("py", NULL), "does not work with this version", class = "NeuralNe_error_install")
  out <- list(status = 1L, stdout = "", stderr = "Traceback\nImportError: libgomp.so.1")
  expect_error(test_install("py", NULL), "libgomp", class = "NeuralNe_error_install")
})

test_that("starting Python removes old installs, and marks its own as in use", {
  home <- local_home()
  withr::local_options(NeuralNe.verbose = FALSE)
  local_stand_in()
  current <- fake_install(home, "ne-1", current = TRUE, days_old = 3.0)
  fake_install(home, "ne-2", days_old = 3.0)
  fake_install(home, "ne-3", days_old = 0.5)
  rscript <- getOption("NeuralNe.python")
  script <- normalizePath(test_path("fixtures", "stand-in.R"), winslash = "/")
  local_mocked_bindings(python_command = function(python, ours) c(rscript, "--vanilla", script))

  # The user's own Python has nothing to do with the installs.
  call_python("echo", list(x = 1L))
  expect_true(dir.exists(file.path(home, "ne-2")))

  withr::local_options(NeuralNe.python = NULL)
  call_python("echo", list(x = 1L))
  expect_setequal(list.files(home), c("current.txt", "ne-1", "ne-3"))
  mark <- file.path(current, "used")
  expect_lt(as.numeric(difftime(Sys.time(), file.mtime(mark), units = "hours")), 1.0)

  # And again while it runs, once the mark is old enough.
  local_mocked_bindings(mark_every = 0L)
  call_python("progress", on_progress = function(event) Sys.setFileTime(mark, Sys.time() - 86400.0))
  expect_lt(as.numeric(difftime(Sys.time(), file.mtime(mark), units = "hours")), 1.0)
})

test_that("a long run keeps the install it started with marked as in use", {
  home <- local_home()
  started_with <- fake_install(home, "ne-1", days_old = 0.5)
  fake_install(home, "ne-2", current = TRUE) # made by another session since
  age <- function() as.numeric(difftime(Sys.time(), file.mtime(file.path(started_with, "used")), units = "hours"))
  seen <- new.env()
  seen$waits <- 0L
  wait <- while_in_use(started_with, function() seen$waits <- seen$waits + 1L)
  wait()
  expect_gt(age(), 11.0)
  local_mocked_bindings(mark_every = 0L)
  wait()
  expect_lt(age(), 1.0)
  expect_identical(seen$waits, 2L)
  # Nothing to mark for the user's own Python.
  expect_null(while_in_use(NULL))
})

test_that("an install that can't be written to is used without a warning", {
  expect_no_warning(mark_used(file.path(local_home(), "not there")))
})

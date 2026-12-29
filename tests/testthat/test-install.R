# Stand in for uv: note the arguments, and make the files that it would.
local_uv <- function(status = 0L, frame = parent.frame()) {
  calls <- new.env()
  calls$all <- list()
  testthat::local_mocked_bindings(uv_run_tool = function(tool, args, ...) {
    calls$all[[length(calls$all) + 1L]] <- args
    calls$folder <- getwd()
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
  shown <- capture_messages(expect_null(install_neuralne("1.0.0")))
  expect_match(paste(shown, collapse = ""), "disk space.*Nothing was installed")
  expect_length(uv$all, 0L)
  expect_length(list.files(home), 0L)
})

test_that("versions and paths are told apart, and mistakes refused", {
  expect_error(what_to_install(), "not been released", class = "NeuralNe_error_install")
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
  expect_null(try_with(system = "Windows", home = strrep("a", 90L)))
  expect_error(try_with(system = "Windows", home = strrep("a", 91L)), "too long", class = "NeuralNe_error_install")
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
  home <- local_home()
  old <- fake_install(home, "i1", current = TRUE)
  uv <- local_uv()
  works <- FALSE
  local_mocked_bindings(
    check_system = function(...) NULL, check_space = function(...) NULL,
    test_install = function(python, call) if (!works) abort_neuralne("install", "broken", call)
  )
  expect_error(suppressMessages(install_neuralne("1.0.0", ask = FALSE)), "broken")
  expect_identical(find_python(), python_in(old))
  expect_setequal(list.files(home), c("current.txt", "i1"))

  works <- TRUE
  python <- suppressMessages(install_neuralne("1.0.0", ask = FALSE))
  expect_identical(find_python(), python)
  expect_identical(python, python_in(uv$folder))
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

test_that("too little disk space is an error", {
  local_mocked_bindings(ps_disk_usage = function(...) list(available = 500000000.0), .package = "ps")
  expect_null(check_space(tempdir(), 499.0, NULL))
  expect_error(check_space(tempdir(), 501.0, NULL), "500 MB is free", class = "NeuralNe_error_install")
})

test_that("old installs are removed, unless current or used in the last day", {
  home <- local_home()
  fake_install(home, "i1", days_old = 3.0)
  fake_install(home, "i2", days_old = 0.5)
  fake_install(home, "i3", current = TRUE, days_old = 3.0)
  dir.create(file.path(home, "mine"))
  Sys.setFileTime(file.path(home, "mine"), Sys.time() - 3.0 * 86400.0)
  remove_old_installs(home)
  expect_setequal(list.files(home), c("current.txt", "i2", "i3", "mine"))
})

test_that("a new install must run, and use this package's message format", {
  out <- list(status = 0L, stdout = "neuralne 1.0.0 (message format 1)\n", stderr = "")
  local_mocked_bindings(run = function(...) out, .package = "processx")
  expect_null(test_install("py", NULL))
  out$stdout <- "neuralne 1.0.0 (message format 2)\n"
  expect_error(test_install("py", NULL), "does not work with this version", class = "NeuralNe_error_install")
  out <- list(status = 1L, stdout = "", stderr = "Traceback\nImportError: libgomp.so.1")
  expect_error(test_install("py", NULL), "libgomp", class = "NeuralNe_error_install")
})

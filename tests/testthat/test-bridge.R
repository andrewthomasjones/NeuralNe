test_that("a request reaches Python with exact numbers, nulls and text", {
  local_stand_in()
  withr::local_envvar(OMP_NUM_THREADS = "1")
  out <- call_python("echo", list(
    files = I("caf\u00e9.gen"), generations = NULL, seed = 1L, share = 0.1 + 0.2, top = Inf, flag = TRUE
  ))
  version <- utils::packageVersion("NeuralNe")
  expect_identical(out$request, paste0(
    "{\"format\":1,\"caller\":\"NeuralNe ", version, "\",\"function\":\"echo\",\"arguments\":",
    "{\"files\":[\"caf\u00e9.gen\"],\"generations\":null,\"seed\":1,",
    "\"share\":0.30000000000000004,\"top\":\"Inf\",\"flag\":true}}"
  ))
  expect_identical(out$threads, "unset")
})

test_that("no arguments are sent as an empty object", {
  local_stand_in()
  expect_match(call_python("echo")$request, "\"arguments\":{}", fixed = TRUE)
})

test_that("progress is passed on in order, and other output is not", {
  local_stand_in()
  seen <- new.env()
  note <- function(event) {
    seen$done <- c(seen$done, event$done)
    seen$stage <- event$stage
    return(NULL)
  }
  expect_no_warning(expect_identical(call_python("progress", on_progress = note), 1L))
  expect_identical(seen$done, c(1L, 2L))
  expect_identical(seen$stage, "training")
})

test_that("Python's warnings become classed warnings", {
  local_stand_in()
  given <- new.env()
  value <- withCallingHandlers(call_python("warn"), NeuralNe_warning = function(warning) {
    given[[warning$code]] <- warning
    return(invokeRestart("muffleWarning"))
  })
  expect_identical(value, "done")
  expect_s3_class(given$loci_dropped, "NeuralNe_warning_loci_dropped")
  expect_identical(conditionMessage(given$loci_dropped), "north: 3 loci {dropped}")
  expect_identical(given$loci_dropped$population, 0L)
  expect_s3_class(given$small_sample, "NeuralNe_warning_small_sample")
  expect_identical(conditionMessage(given$small_sample), "few individuals")
})

test_that("Python's errors become classed errors, from the function the user called", {
  local_stand_in()
  user_function <- function(code) call_python("fail", list(code = code))
  error <- expect_error(user_function("file_not_found"), class = "NeuralNe_error_file_not_found")
  expect_s3_class(error, "NeuralNe_error")
  expect_identical(conditionMessage(error), "a {bad} value")
  expect_identical(as.character(error$call[[1L]]), "user_function")
  expect_error(user_function("internal"), "probably a mistake in NeuralNe", class = "NeuralNe_error_internal")
})

test_that("a Python package of another message format is refused, saying which side to update", {
  local_stand_in()
  expect_error(call_python("old"), "pip install --upgrade", class = "NeuralNe_error_version_mismatch")
  expect_error(call_python("new"), "Update the R package", class = "NeuralNe_error_version_mismatch")
})

test_that("no answer from Python is an error that says why", {
  local_stand_in()
  expect_error(call_python("no_package"), "does not have the package", class = "NeuralNe_error_no_python")
  expect_warning(
    expect_error(call_python("die"), "exit status 9.*Killed \\{here\\}", class = "NeuralNe_error_stopped"),
    "3 loci dropped", class = "NeuralNe_warning_loci_dropped"
  )
})

test_that("a warning names the function, without arguments for R to cut off", {
  user_function <- function(files) call_python("warn")
  local_stand_in()
  seen <- new.env()
  note <- function(warning) {
    seen$given <- c(seen$given, list(warning))
    return(rlang::cnd_muffle(warning))
  }
  withCallingHandlers(user_function("a long name"), NeuralNe_warning = note)
  withCallingHandlers(do.call(user_function, list("a long name")), NeuralNe_warning = note)
  expect_length(seen$given, 4L)
  expect_identical(conditionCall(seen$given[[1L]]), quote(user_function()))
  expect_null(conditionCall(seen$given[[3L]])) # its call holds the whole function
})

test_that("Python is stopped when the call is interrupted", {
  skip_on_cran()
  local_stand_in()
  pid_file <- withr::local_tempfile()
  local_mocked_bindings(listen = function(process, on_progress, on_wait) {
    while (!file.exists(pid_file) || !length(readLines(pid_file))) Sys.sleep(0.05)
    return(rlang::interrupt())
  })
  stopped <- tryCatch(call_python("wait", list(pid_file = pid_file)), interrupt = function(condition) "stopped")
  expect_identical(stopped, "stopped")
  pids <- as.integer(c(readLines(pid_file), readLines(paste0(pid_file, "-child"))))
  expect_length(pids, 2L)
  # Windows ends a program a moment after it is told to. Left alone, these would run for a minute.
  deadline <- Sys.time() + 10.0
  while (any(pids %in% ps::ps_pids()) && Sys.time() < deadline) Sys.sleep(0.05)
  expect_false(any(pids %in% ps::ps_pids()))
})

test_that("Python is ended even if the user interrupts the wait for it", {
  seen <- new.env()
  process <- list(
    is_alive = function() TRUE, interrupt = function() NULL, wait = function(...) rlang::interrupt(),
    kill_tree = function() assign("ended", TRUE, envir = seen)
  )
  local_mocked_bindings(on_windows = function() FALSE)
  tryCatch(stop_python(process), interrupt = function(condition) NULL)
  expect_true(seen$ended)
})

test_that("a run marks the install as in use, and leaves no temporary folder", {
  local_stand_in()
  home <- local_home()
  folder <- fake_install(home, "ne-1", current = TRUE, days_old = 3.0)
  # The stand-in runs whatever python_command() says, so the install's own Python need not work.
  rscript <- file.path(R.home("bin"), "Rscript")
  script <- normalizePath(test_path("fixtures", "stand-in.R"), winslash = "/")
  local_mocked_bindings(python_command = function(python, ours) c(rscript, "--vanilla", script))
  before <- list.files(tempdir(), pattern = "^neuralne-")
  call_python("echo")
  expect_lt(as.numeric(difftime(Sys.time(), file.mtime(file.path(folder, "used")), units = "mins")), 5.0)
  expect_identical(list.files(tempdir(), pattern = "^neuralne-"), before)
})

test_that("both packages use the same message format", {
  codes <- test_path("..", "..", "python", "src", "neuralne", "codes.py")
  skip_if_not(file.exists(codes), "the Python source is not here")
  line <- grep("^MESSAGE_FORMAT", readLines(codes), value = TRUE)
  expect_identical(sub("^[^=]*= *([0-9]+).*$", "\\1", line), as.character(message_format))
})

test_that("Python does not see R's thread limits or library folders, but a user's own sees theirs", {
  inherited <- c(
    PATH = "/bin", LD_LIBRARY_PATH = "/r/lib:/mine", DYLD_FALLBACK_LIBRARY_PATH = file.path("/r", "lib"),
    OMP_NUM_THREADS = "1", MKL_NUM_THREADS = "1", MY_OMP_X = "kept"
  )
  inductor <- c(TORCHINDUCTOR_CACHE_DIR = file.path(tempdir(), "torchinductor"))
  expect_identical(python_environment(TRUE, inherited, r_home = "/r"), c(PATH = "/bin", MY_OMP_X = "kept", inductor))
  expect_identical(
    python_environment(FALSE, inherited, r_home = "/r"),
    c(PATH = "/bin", LD_LIBRARY_PATH = "/mine", MY_OMP_X = "kept", PYTHONSAFEPATH = "1", inductor)
  )
  expect_identical(python_environment(TRUE, c(TORCHINDUCTOR_CACHE_DIR = "/own")), c(TORCHINDUCTOR_CACHE_DIR = "/own"))
})

test_that("only our own Python ignores the user's Python settings", {
  expect_true("-I" %in% python_command("py", ours = TRUE))
  expect_false("-I" %in% python_command("py", ours = FALSE))
})

test_that("neuralne that a user's own Python finds through PYTHONPATH is used", {
  skip_on_cran()
  python <- Sys.which("python3")
  new_enough <- c("-c", shQuote("import sys; sys.exit(sys.version_info < (3, 11))"))
  works <- nzchar(python) && identical(system2(python, new_enough, stdout = FALSE, stderr = FALSE), 0L)
  skip_if_not(works, "there is no python3 of version 3.11 or later")
  packages <- withr::local_tempdir()
  dir.create(file.path(packages, "neuralne"))
  file.create(file.path(packages, "neuralne", "__init__.py"))
  writeLines(c(
    "import json, sys",
    "answer = {'ok': True, 'value': 'found', 'format': 1, 'version': '9.9.9', 'warnings': []}",
    "json.dump(answer, open(sys.argv[3], 'w'))"
  ), file.path(packages, "neuralne", "__main__.py"))
  # A file there must not stand in for one of Python's own modules.
  working <- withr::local_tempdir()
  writeLines("raise SystemExit('the working directory was searched')", file.path(working, "json.py"))
  withr::local_dir(working)
  withr::local_options(NeuralNe.python = unname(python))
  withr::local_envvar(PYTHONPATH = packages)
  expect_identical(call_python("anything"), "found")
})

test_that("the real Python package answers", {
  skip_on_cran()
  skip_if_not(has_neuralne(), "neuralne is not installed")
  folder <- withr::local_tempdir()
  expect_identical(call_python("cached_models", list(cache_dir = folder))$bytes, list())
  expect_error(call_python("check_data", list(files = "none.gen")), class = "NeuralNe_error_file_not_found")
})

test_that("Python's words for values become R's, but not in the user's own names", {
  expect_identical(as_r_words("a must be True or False, got None"), "a must be TRUE or FALSE, got NULL")
  expect_identical(
    as_r_words("max_time must be above 0, or None for no limit, got -inf"),
    "max_time must be above 0, or NULL for no limit, got -Inf"
  )
  written <- "there is no file my None file.gen or 'a True b' or None.gen"
  expect_identical(as_r_words(written), written)
})

test_that("waiting is called on whether or not there is news", {
  local_stand_in()
  seen <- new.env()
  seen$waits <- 0L
  call_python("echo", on_wait = function() assign("waits", seen$waits + 1L, envir = seen))
  expect_gt(seen$waits, 1L)
})

test_that("a file that is not a program is an error that names it", {
  local_home()
  own <- withr::local_tempfile(lines = "not a program", pattern = "mine")
  withr::local_options(NeuralNe.python = own)
  expect_error(call_python("echo"), "mine.*can't be run", class = "NeuralNe_error_no_python")
})

test_that("an error for lack of a function or an argument says which package to update", {
  local_stand_in()
  local_mocked_bindings(python_release = "0.1.0a2")
  ask <- function(version, message, code = "invalid_input") {
    return(expect_error(
      call_python("unknown", list(version = version, message = message, code = code)), class = "NeuralNe_error"
    ))
  }
  unknown <- c(
    "no function 'write_genepop': choose from estimate_ne", "missing a required argument: 'new' (from A to B)",
    "got an unexpected keyword argument 'check' (from A to B)",
    "TrainingOptions.__init__() got an unexpected keyword argument 'new' (from A to B)"
  )
  for (message in unknown) {
    old <- ask("0.1.0a1", message)
    expect_s3_class(old, "NeuralNe_error_version_mismatch")
    expect_match(conditionMessage(old), "0.1.0a1 is too old", fixed = TRUE)
    expect_match(conditionMessage(old), "in the Python that you named", fixed = TRUE)
    expect_match(gsub("\\s+", " ", conditionMessage(old)), message, fixed = TRUE)
  }
  new <- ask("0.1.0", unknown[1L])
  expect_s3_class(new, "NeuralNe_error_version_mismatch")
  expect_match(conditionMessage(new), "0.1.0 is too new", fixed = TRUE)
  expect_match(conditionMessage(new), "Update the R package", fixed = TRUE)

  # Our own Python is updated by installing it again.
  withr::with_options(list(NeuralNe.python = NULL), expect_match(update_hint(), "install_neuralne()", fixed = TRUE))

  # The user's own words are not taken for Python's.
  echoed <- ask("0.1.0a1", "markers must be auto or snps, got \"unexpected keyword argument '\"")
  expect_s3_class(echoed, "NeuralNe_error_invalid_input")

  # Any other error is as it was, and so is this one where the versions fit or can't be compared.
  expect_s3_class(ask("0.1.0a1", "ne must be above 1"), "NeuralNe_error_invalid_input")
  expect_s3_class(ask("0.1.0a1", unknown[1L], "internal"), "NeuralNe_error_internal")
  expect_s3_class(ask("0.1.0a2", unknown[1L]), "NeuralNe_error_invalid_input")
  expect_s3_class(ask("0.1.0a1.dev3", unknown[1L]), "NeuralNe_error_invalid_input")
})

test_that("versions of the Python package are put in order", {
  ordered <- c("0.1.0a1", "0.1.0a2", "0.1.0a10", "0.1.0b1", "0.1.0rc1", "0.1.0", "0.1.1a1", "0.2.0", "0.10.0")
  for (i in seq_along(ordered)) {
    expect_identical(
      vapply(ordered, is_older, logical(1L), than = ordered[i], USE.NAMES = FALSE), seq_along(ordered) < i
    )
  }
  expect_false(is_older("0.0.1.dev1", "0.1.0"))
})

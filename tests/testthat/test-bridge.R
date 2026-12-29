test_that("a request reaches Python with exact numbers, nulls and text", {
  local_stand_in()
  withr::local_envvar(OMP_NUM_THREADS = "1")
  out <- call_python("echo", list(
    files = I("caf\u00e9.gen"), generations = NULL, seed = 1L, share = 0.1 + 0.2, top = Inf, flag = TRUE
  ))
  version <- utils::packageVersion("NeuralNe")
  expect_identical(out$request, paste0(
    "{\"format\":1,\"caller\":\"NeuralNe ", version, "\",\"function\":\"echo\",\"arguments\":",
    "{\"files\":[\"caf\u00e9.gen\"],\"generations\":null,\"seed\":1,\"share\":0.3,\"top\":\"Inf\",\"flag\":true}}"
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
  expect_error(call_python("old"), "install_neuralne", class = "NeuralNe_error_version_mismatch")
  expect_error(call_python("new"), "Update the R package", class = "NeuralNe_error_version_mismatch")
})

test_that("no answer from Python is an error that says why", {
  local_stand_in()
  expect_error(call_python("no_package"), "does not have the package", class = "NeuralNe_error_no_python")
  error <- expect_error(call_python("die"), "exit status 9", class = "NeuralNe_error_stopped")
  expect_match(conditionMessage(error), "Killed {here}", fixed = TRUE)
})

test_that("Python is stopped when the call is interrupted", {
  skip_on_cran()
  local_stand_in()
  pid_file <- withr::local_tempfile()
  local_mocked_bindings(listen = function(process, on_progress) {
    while (!file.exists(pid_file) || !length(readLines(pid_file))) Sys.sleep(0.05)
    return(rlang::interrupt())
  })
  stopped <- tryCatch(call_python("wait", list(pid_file = pid_file)), interrupt = function(condition) "stopped")
  expect_identical(stopped, "stopped")
  expect_false(as.integer(readLines(pid_file)) %in% ps::ps_pids())
})

test_that("Python does not see R's library folders or thread limits", {
  kept <- python_environment(c(
    PATH = "/bin", LD_LIBRARY_PATH = "/R", DYLD_FALLBACK_LIBRARY_PATH = "/R", OMP_NUM_THREADS = "1",
    MKL_NUM_THREADS = "1", KMP_DUPLICATE_LIB_OK = "TRUE", MY_OMP_X = "kept"
  ))
  expect_identical(kept, c(PATH = "/bin", MY_OMP_X = "kept"))
})

test_that("the real Python package answers", {
  skip_on_cran()
  skip_if_not(has_neuralne(), "neuralne is not installed")
  folder <- withr::local_tempdir()
  expect_identical(call_python("cached_models", list(cache_dir = folder))$bytes, list())
  expect_error(call_python("check_data", list(files = "none.gen")), class = "NeuralNe_error_file_not_found")
})

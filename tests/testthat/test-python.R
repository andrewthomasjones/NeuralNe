test_that("installs go in the user's own folder unless told otherwise", {
  withr::local_options(NeuralNe.python_home = NULL)
  withr::local_envvar(R_USER_DATA_DIR = "/data", R_USER_CACHE_DIR = "/cache")
  local_mocked_bindings(on_windows = function() FALSE)
  expect_match(python_home(), "^/data/.*NeuralNe/python$")
  local_mocked_bindings(on_windows = function() TRUE)
  expect_match(python_home(), "^/cache/.*NeuralNe/python$")
  withr::local_options(NeuralNe.python_home = "/elsewhere")
  expect_identical(python_home(), "/elsewhere")
  withr::local_options(NeuralNe.python_home = "elsewhere")
  expect_error(python_home(), "full path", class = "NeuralNe_error_invalid_input")
})

test_that("the install named by current.txt is used, if it is there", {
  home <- local_home()
  expect_null(find_python())
  expect_false(has_neuralne())
  fake_install(home, "ne-1")
  expect_null(find_python())
  used <- fake_install(home, "ne-2", current = TRUE)
  expect_identical(find_python(), python_in(used))
  expect_true(has_neuralne())
  unlink(used, recursive = TRUE)
  expect_null(find_python())
  writeLines(character(), file.path(home, "current.txt"))
  expect_null(find_python())
})

test_that("a Python named by the user comes first", {
  home <- local_home()
  fake_install(home, "ne-1", current = TRUE)
  own <- withr::local_tempfile(lines = "")
  withr::local_options(NeuralNe.python = own)
  expect_identical(require_python(), own)
  withr::local_options(NeuralNe.python = "no-such-python")
  expect_false(has_neuralne())
  expect_error(require_python(), "no-such-python", class = "NeuralNe_error_no_python")
  withr::local_options(NeuralNe.python = home) # an environment's folder rather than its Python
  expect_error(require_python(), "no Python at", class = "NeuralNe_error_no_python")
})

test_that("without Python, a script gets an error that says what to run", {
  local_home()
  rlang::local_interactive(FALSE)
  expect_snapshot(require_python(), error = TRUE)
  expect_error(require_python(), class = "NeuralNe_error_no_python")
})

test_that("without Python, a person is offered the install", {
  local_home()
  rlang::local_interactive(TRUE)
  answer <- FALSE
  local_mocked_bindings(
    ask_to_install = function(gpu) answer, what_to_install = function(...) "this",
    install = function(wanted, call) paste("installed", wanted), check_system = function(...) NULL
  )
  expect_message(
    expect_error(require_python(), class = "NeuralNe_error_no_python"), "not installed yet"
  )
  answer <- TRUE
  expect_message(expect_identical(require_python(), "installed this"), "not installed yet")

  # Refused before the question, not after a yes.
  local_mocked_bindings(check_system = function(...) stop("no PyTorch here", call. = FALSE))
  expect_no_message(expect_error(require_python(), "no PyTorch here"))
})

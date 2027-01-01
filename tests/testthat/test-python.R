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
  for (wrong in list(TRUE, c("a", "b"), NA_character_)) {
    withr::local_options(NeuralNe.python = wrong)
    expect_error(require_python(), "path of one Python", class = "NeuralNe_error_invalid_input")
  }
})

test_that("without Python, a script gets an error that says what to run", {
  local_home()
  rlang::local_interactive(FALSE)
  expect_snapshot(require_python(), error = TRUE)
  expect_error(require_python(), class = "NeuralNe_error_no_python")
})

test_that("without Python, a person is offered the install", {
  home <- local_home()
  rlang::local_interactive(TRUE)
  answer <- FALSE
  local_mocked_bindings(
    ask_to_install = function(gpu) answer, what_to_install = function(...) "this",
    install = function(wanted, call) {
      fake_install(home, "ne-1", current = TRUE)
      return("the same, written otherwise")
    },
    check_system = function(...) NULL
  )
  expect_message(
    expect_error(require_python(), class = "NeuralNe_error_no_python"), "not installed yet"
  )
  answer <- TRUE
  # As start_python() writes it, or it would take our own Python for one of the user's.
  expect_message(expect_identical(require_python(), python_in(file.path(home, "ne-1"))), "not installed yet")
  unlink(file.path(home, "current.txt"))

  # Refused before the question, not after a yes.
  local_mocked_bindings(check_system = function(...) stop("no PyTorch here", call. = FALSE))
  expect_no_message(expect_error(require_python(), "no PyTorch here"))
})

test_that("a wrong argument is refused before Python is looked for", {
  local_home()
  wrong <- list(
    quote(check_data(5L)), quote(read_genepop(c("a", "b"))), quote(simulate_pop(9L, 5L, 5L, verbose = "yes")),
    quote(train_ne_model(5L)), quote(estimate_ne(5L)), quote(ne_cache_models(1L)), quote(ne_cache_size(1L)),
    quote(ne_cache_clear(1L))
  )
  for (call in wrong) {
    expect_error(eval(call), class = "NeuralNe_error_invalid_input")
  }
})

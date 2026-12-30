# Answers of a Python, by what it is asked: its versions, whether its packages load, and its message format.
local_python <- function(versions, format, sums = said(""), frame = parent.frame()) {
  testthat::local_mocked_bindings(run_python = function(python, arguments, ...) {
    if (arguments[1L] != "-c") {
      return(format)
    }
    return(if (identical(arguments[2L], python_sums)) sums else versions)
  }, .env = frame)
  return(invisible(NULL))
}

# What the report says and returns.
report <- function() {
  said <- testthat::capture_messages({
    found <- neuralne_sitrep()
  })
  return(list(said = said, found = found))
}
said <- function(text, status = 0L, stderr = "") list(status = status, stdout = text, stderr = stderr)

test_that("a Python that works is shown with its versions", {
  home <- local_home()
  python <- python_in(fake_install(home, "ne-1", current = TRUE))
  local_python(said("python 3.13.1\r\nneuralne 9.9.9\r\ntorch 2.9.1\r\n"), said("9.9.9 (message format 1)\n"))
  got <- report()
  found <- got$found
  expect_identical(found$python, python)
  expect_false(found$own)
  expect_true(found$works)
  expect_null(found$problem)
  expect_identical(found$versions, c(python = "3.13.1", neuralne = "9.9.9", torch = "2.9.1"))
  expect_match(got$said, "neuralne 9.9.9", fixed = TRUE)
  expect_match(got$said, "The Python package works", fixed = TRUE)
})

test_that("what is wrong is said, and is not an error", {
  local_home()
  got <- report()
  found <- got$found
  expect_match(got$said, "not installed.*install_neuralne")
  expect_false(found$works)
  expect_null(found$python)

  own <- withr::local_tempfile()
  withr::local_options(NeuralNe.python = own)
  got <- report()
  found <- got$found
  expect_match(got$said, "no such file", fixed = TRUE)
  expect_no_match(got$said, "install_neuralne")
  expect_true(found$own)

  file.create(own)
  local_python(said("", 1L, "Traceback\nPackageNotFoundError: {neuralne}\n"), said("not asked"))
  got <- report()
  found <- got$found
  expect_match(got$said, "PackageNotFoundError: {neuralne}", fixed = TRUE)
  expect_identical(found$problem, "PackageNotFoundError: {neuralne}")

  local_python(said("python 3.12.0\nneuralne 9.0.0\n"), said("9.0.0 (message format 2)\n"))
  got <- report()
  found <- got$found
  expect_match(got$said, "neuralne 9.0.0 does not work", fixed = TRUE)
  expect_false(found$works)
})

test_that("a package that is there but can't be loaded is a problem", {
  python_in(fake_install(local_home(), "ne-1", current = TRUE))
  local_python(
    said("python 3.13.1\nneuralne 9.9.9\ntorch 2.9.1\n"), said("9.9.9 (message format 1)\n"),
    sums = said("", 1L, "Traceback\nImportError: DLL load failed\n")
  )
  got <- report()
  expect_false(got$found$works)
  expect_identical(got$found$problem, "ImportError: DLL load failed")
  expect_identical(got$found$versions[["torch"]], "2.9.1")
})

test_that("only our own Python is run without the user's settings", {
  ours <- python_in(fake_install(local_home(), "ne-1", current = TRUE))
  asked <- new.env()
  local_mocked_bindings(run = function(command, args, ...) {
    asked$last <- args
    return(said(""))
  }, .package = "processx")
  run_python(ours, "--version")
  expect_identical(asked$last, c("-I", "-X", "utf8", "--version"))
  run_python("python3", "--version")
  expect_identical(asked$last, c("-X", "utf8", "--version"))
})

test_that("a file that is not a program is a problem, not an error", {
  file <- withr::local_tempfile()
  file.create(file)
  answer <- run_python(file, "--version", ours = FALSE)
  expect_identical(answer$status, 1L)
  expect_true(nzchar(answer$stderr))
})

test_that("the real Python package is recognised", {
  skip_on_cran()
  skip_if_not(has_neuralne())
  found <- report()$found
  expect_true(found$works)
  expect_named(found$versions, c("python", "neuralne", "torch"))
})

test_that("a package that works but is old is said to need an update", {
  python_in(fake_install(local_home(), "ne-1", current = TRUE))
  local_mocked_bindings(python_release = "0.1.0a2")
  shown <- function(version) {
    local_python(
      said(paste0("python 3.13.1\nneuralne ", version, "\ntorch 2.9.1\n")), said("1 (message format 1)\n"),
      frame = parent.frame()
    )
    return(report())
  }
  old <- shown("0.1.0a1")
  expect_true(old$found$works)
  expect_match(old$said, "older than the one.*install_neuralne")
  own <- withr::local_tempfile()
  file.create(own)
  withr::with_options(list(NeuralNe.python = own), {
    expect_match(shown("0.1.0a1")$said, "older than the one.*pip install --upgrade")
  })
  expect_no_match(shown("0.1.0a2")$said, "than the one")
  expect_no_match(shown("0.1.0")$said, "than the one")
})

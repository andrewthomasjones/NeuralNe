test_that("no help page uses dontrun, which CRAN dislikes where a guard would do", {
  root <- test_path("..", "..")
  in_source <- dir.exists(file.path(root, "man"))
  pages <- if (in_source) tools::Rd_db(dir = root) else tools::Rd_db("NeuralNe")
  expect_gt(length(pages), 0L)
  uses <- vapply(pages, function(page) any(grepl("\\dontrun", as.character(page), fixed = TRUE)), logical(1L))
  expect_identical(names(pages)[uses], character())
})

test_that("every class of warnings and errors is documented", {
  root <- test_path("..", "..")
  codes <- file.path(root, "python", "src", "neuralne", "codes.py")
  skip_if_not(file.exists(codes), "the Python source is not here")
  found_in <- function(text, pattern) unique(unlist(regmatches(text, gregexpr(pattern, text, perl = TRUE))))
  listed <- paste(readLines(codes), collapse = "\n")
  parts <- strsplit(listed, "ERROR_CODES = {", fixed = TRUE)[[1L]]
  python <- lapply(parts, found_in, pattern = "(?<=\n    \")[a-z_]+(?=\":)")
  code <- unlist(lapply(list.files(file.path(root, "R"), full.names = TRUE), function(file) {
    return(paste(readLines(file), collapse = "\n"))
  }))
  own <- found_in(code, "(?<=abort_neuralne\\()\\s*\"[a-z_]+(?=\")")
  own <- gsub("^\\s*\"", "", own)
  page <- paste(readLines(file.path(root, "man", "NeuralNe_conditions.Rd")), collapse = "\n")
  documented <- function(kind) sort(found_in(page, paste0("(?<=item \\\\code\\{NeuralNe_", kind, "_)[a-z_]+(?=\\})")))
  expect_true("install" %in% own)
  expect_identical(documented("warning"), sort(python[[1L]]))
  expect_identical(documented("error"), sort(unique(c(python[[2L]], own))))
})

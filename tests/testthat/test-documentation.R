test_that("no help page uses dontrun, which CRAN dislikes where a guard would do", {
  root <- test_path("..", "..")
  in_source <- dir.exists(file.path(root, "man"))
  pages <- if (in_source) tools::Rd_db(dir = root) else tools::Rd_db("NeuralNe")
  expect_gt(length(pages), 0L)
  uses <- vapply(pages, function(page) any(grepl("\\dontrun", as.character(page), fixed = TRUE)), logical(1L))
  expect_identical(names(pages)[uses], character())
})

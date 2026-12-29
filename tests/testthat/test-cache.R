test_that("ne_cache_dir() follows R_USER_CACHE_DIR and names the package", {
  withr::local_envvar(R_USER_CACHE_DIR = file.path(tempdir(), "user-cache"))
  expect_identical(
    ne_cache_dir(),
    file.path(tempdir(), "user-cache", "R", "NeuralNe")
  )
})

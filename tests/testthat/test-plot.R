test_that("the curve is the posterior between the limits of the prior", {
  mixture <- data.frame(weight = c(0.25, 0.75), mean = c(2.0, 2.5), sd = c(0.25, 0.125))
  shape <- posterior_curve(mixture, c(10.0, 1000.0), points = 5L)
  expect_equal(shape$ne, 10.0^c(1.0, 1.5, 2.0, 2.5, 3.0), tolerance = 1e-12)
  at <- c(1.0, 1.5, 2.0, 2.5, 3.0)
  expect_equal(shape$density, 0.25 * dnorm(at, 2.0, 0.25) + 0.75 * dnorm(at, 2.5, 0.125), tolerance = 1e-12)
})

test_that("each estimate is drawn with its name, its median and its intervals", {
  withr::local_pdf(NULL)
  drawn <- new.env()
  note <- function(kind) {
    return(function(...) drawn$calls <- c(drawn$calls, list(c(list(kind), list(...)))))
  }
  local_mocked_bindings(
    text = note("text"), segments = note("segments"), points = note("points"), .package = "graphics"
  )
  result <- estimates()
  expect_invisible(plot(result))
  of <- function(kind) Filter(function(each) each[[1L]] == kind, drawn$calls)
  expect_identical(vapply(of("text"), function(each) each[[4L]], ""), c(
    "north.gen, population 2: 126 (99.5 % interval 12.7 to 1,430)", "a.gen, b.gen: 80 (99.5 % interval 20.5 to 300)"
  ))
  expect_identical(vapply(of("points"), function(each) each[[2L]], 0.0), c(125.55, 80.0))
  # The name starts at the prior's lower limit, where the axis does.
  expect_identical(vapply(of("text"), function(each) each[[2L]], 0.0), c(10.0, 10.0))
  # Wider intervals first and thinner.
  expect_identical(vapply(of("segments"), function(each) each[[2L]], 0.0), c(12.74, 47.25, 20.5, 60.0))
  expect_identical(vapply(of("segments"), function(each) each[[4L]], 0.0), c(1431.2, 336.9, 300.0, 100.5))
  expect_identical(vapply(of("segments"), function(each) each$lwd, 0.0), c(2.0, 4.0, 2.0, 4.0))
})

test_that("an estimate is drawn without a curve if all of its posterior is beyond the prior", {
  withr::local_pdf(NULL)
  drawn <- new.env()
  note <- function(kind) {
    return(function(...) drawn$kinds <- c(drawn$kinds, kind))
  }
  local_mocked_bindings(
    polygon = note("curve"), lines = note("curve"), points = note("median"), text = note("name"), .package = "graphics"
  )
  result <- estimates()
  result$mixtures$mean[1L:2L] <- 60.0
  plot(result)
  expect_identical(drawn$kinds, c("median", "name", "curve", "curve", "median", "name"))
})

test_that("each curve ends at the limits of its own model's prior", {
  withr::local_pdf(NULL)
  drawn <- new.env()
  local_mocked_bindings(
    polygon = function(x, ...) drawn$ends <- c(drawn$ends, list(range(x))), .package = "graphics"
  )
  result <- estimates()
  result$models[[2L]]$settings$prior <- c(20.0, 500.0)
  plot(result)
  expect_equal(drawn$ends, list(c(10.0, 2000.0), c(20.0, 500.0)), tolerance = 1e-12)
})

test_that("a model's losses are drawn as the progress shows them", {
  withr::local_pdf(NULL)
  drawn <- new.env()
  local_mocked_bindings(matlines = function(x, y, ...) drawn$lines <- list(x, unname(y)), .package = "graphics")
  model <- estimates()$models[[1L]]
  expect_invisible(plot(model))
  expect_identical(drawn$lines, list(c(10.0, 20.0), exp(cbind(c(1.75, 1.0), c(1.5, 1.25)))))
  model$history$loss <- NaN
  expect_error(plot(model), "no record", class = "NeuralNe_error_invalid_input")
})

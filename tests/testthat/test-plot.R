# Building a plot opens a device, which would otherwise write Rplots.pdf here.
withr::local_pdf(NULL, .local_envir = testthat::teardown_env())

test_that("the curve is the density of Ne over the whole posterior", {
  mixture <- data.frame(weight = c(0.25, 0.75), mean = c(2.0, 2.5), sd = c(0.25, 0.125))
  shape <- posterior_curve(mixture, points = 5L)
  # Six standard deviations beyond the outer means: log10 Ne from 0.5 to 3.5.
  at <- seq(0.5, 3.5, length.out = 5L)
  expect_equal(shape$ne, 10.0^at, tolerance = 1e-12)
  density <- 0.25 * dnorm(at, 2.0, 0.25) + 0.75 * dnorm(at, 2.5, 0.125)
  expect_equal(shape$density, density / 10.0^at, tolerance = 1e-12)
  # Interval ends are on the grid, so the shaded part ends where the interval does.
  with_ends <- posterior_curve(mixture, points = 5L, ends = c(80.0, 300.0))
  expect_true(all(c(80.0, 300.0) %in% with_ends$ne))
})

test_that("each estimate is drawn with its name, its median and its intervals", {
  drawn <- plot(estimates())
  expect_s3_class(drawn, "ggplot")
  lines <- ggplot2::layer_data(drawn, 4L)
  # The first estimate is on top. Wider intervals come first and are thinner.
  expect_identical(lines$y, c(2.0, 1.0, 2.0, 1.0))
  expect_equal(lines$x, c(12.74, 20.5, 47.25, 60.0), tolerance = 1e-12)
  expect_equal(lines$xend, c(1431.2, 300.0, 336.9, 100.5), tolerance = 1e-12)
  expect_lt(lines$linewidth[1L], lines$linewidth[3L])
  points <- ggplot2::layer_data(drawn, 5L)
  expect_equal(points$x, c(125.55, 80.0), tolerance = 1e-12)
  expect_identical(as.numeric(points$y), c(2.0, 1.0))
  axis <- drawn$scales$get_scales("y")
  expect_identical(as.numeric(axis$breaks), c(2.0, 1.0))
  expect_identical(axis$labels, c("c.gen, population 2", "a.gen, b.gen"))
  expect_s3_class(axis$secondary.axis, "waiver") # no numbers on the right
  expect_identical(drawn$labels$title, "Effective population size")
  expect_match(
    drawn$labels$subtitle, "Posterior distribution, with its median and 99.5% credible interval", fixed = TRUE
  )
  expect_identical(as.integer(points$shape), rep(18L, 2L)) # a plain diamond
  expect_identical(unique(as.character(points$colour)), colours[["main"]])
  x_axis <- drawn$scales$get_scales("x")
  expect_identical(x_axis$trans$name, "identity") # not logged
})

test_that("curves follow the whole posterior, beyond the prior, and are darker inside the interval", {
  result <- estimates()
  result$mixtures$sd <- 0.5 # wide enough to leave every prior
  result$models[[1L]]$settings$prior <- c(20.0, 500.0)
  result$models[[2L]]$settings$prior <- c(20.0, 500.0)
  result$estimates$lower_99.5[2L] <- 50.0
  result$estimates$upper_99.5[2L] <- 120.0
  drawn <- plot(result)
  whole <- ggplot2::layer_data(drawn, 1L)
  dark <- ggplot2::layer_data(drawn, 2L)
  of <- function(table, row) range(table$x[table$group == row])
  first <- unique(whole$group[whole$ymin == 2.0])
  second <- unique(whole$group[whole$ymin == 1.0])
  expect_lt(of(whole, first)[1L], 20.0)
  expect_gt(of(whole, first)[2L], 500.0)
  expect_lt(of(whole, second)[1L], 20.0)
  expect_gt(of(whole, second)[2L], 500.0)
  limits <- ggplot2::ggplot_build(drawn)$layout$panel_params[[1L]]$x.range
  expect_lte(limits[1L], min(of(whole, first)[1L], 20.0))
  expect_gte(limits[2L], max(of(whole, first)[2L], 500.0))
  expect_equal(max(whole$ymax[whole$group == second]), 1.7, tolerance = 1e-12)
  expect_equal(of(dark, second), c(50.0, 120.0), tolerance = 1e-10)
  expect_equal(of(dark, first), c(12.74, 1431.2), tolerance = 1e-10)
})

test_that("a curve is drawn even when the whole posterior is outside the prior", {
  result <- estimates()
  result$mixtures$mean <- 4.0
  result$mixtures$sd <- 0.1 # every curve is above the prior's upper limit of 2000
  result$estimates$lower_99.5 <- 5000.0
  result$estimates$upper_99.5 <- 90000.0
  drawn <- plot(result)
  whole <- ggplot2::layer_data(drawn, 1L)
  expect_length(drawn$layers, 5L)
  expect_gt(nrow(whole), 0L)
  expect_gt(min(whole$x), 2000.0)
  limits <- ggplot2::ggplot_build(drawn)$layout$panel_params[[1L]]$x.range
  expect_gte(limits[2L], max(whole$x))
  expect_no_warning(ggplot2::ggplotGrob(drawn))
})

test_that("the x axis covers the estimates and intervals beyond the curves", {
  result <- estimates()
  result$mixtures$mean <- 2.0
  result$mixtures$sd <- 0.1 # curves from 25 to 400
  result$estimates$estimate[2L] <- 5.0
  result$estimates$upper_99.5[1L] <- 50000.0
  drawn <- plot(result)
  limits <- ggplot2::ggplot_build(drawn)$layout$panel_params[[1L]]$x.range
  expect_lte(limits[1L], 5.0)
  expect_gte(limits[2L], 50000.0)
  expect_no_warning(ggplot2::ggplotGrob(drawn))
})

test_that("the shaded interval keeps its ends when they fall in a flat tail", {
  result <- estimates()
  mixture <- data.frame(weight = c(0.9, 0.1), mean = c(2.0, 2.5), sd = c(0.08, 0.3))
  result$mixtures <- do.call(rbind, lapply(1L:2L, function(i) {
    return(data.frame(dataset = result$estimates$dataset[i], population = result$estimates$population[i], mixture))
  }))
  result$estimates$lower_99.5 <- 58.8
  result$estimates$upper_99.5 <- 1224.6
  drawn <- plot(result)
  dark <- ggplot2::layer_data(drawn, 2L)
  of <- function(table, row) range(table$x[table$group == row])
  first <- unique(dark$group[dark$ymin == 2.0])
  expect_equal(of(dark, first), c(58.8, 1224.6), tolerance = 1e-10)
})

test_that("the x axis uses the drawn data, not the prior", {
  result <- estimates()
  result$models[[1L]]$settings$prior <- c(1.0, 100000.0)
  result$models[[2L]]$settings$prior <- c(1.0, 100000.0)
  drawn <- plot(result)
  limits <- ggplot2::ggplot_build(drawn)$layout$panel_params[[1L]]$x.range
  expect_lt(limits[2L], 10000.0)
  expect_lt(diff(limits), 10000.0) # not stretched to the prior's 1 to 100,000
})

test_that("a model's losses are drawn as the progress shows them", {
  model <- estimates()$models[[1L]]
  model$history$training_loss[1L] <- NaN
  drawn <- plot(model)
  expect_equal(drawn$data$loss, exp(c(1.5, 1.25, 1.0)), tolerance = 1e-12)
  expect_identical(drawn$data$step, c(10.0, 20.0, 20.0))
  expect_identical(as.character(drawn$data$kind), c("Validation data", "Validation data", "Fitting data"))
  expect_no_warning(ggplot2::ggplot_build(drawn))
  model$history$loss <- NaN
  expect_error(plot(model), "no record", class = "NeuralNe_error_invalid_input")
})

test_that("a ring marks the model that was kept, if Python says which", {
  model <- estimates()$models[[1L]]
  expect_no_match(plot(model)$labels$subtitle, "ring")
  expect_no_error(ggplot2::ggplot_build(plot(model)))
  model$kept_step <- 10L
  drawn <- plot(model)
  expect_match(drawn$labels$subtitle, "ring")
  ring <- ggplot2::layer_data(drawn, 3L)
  expect_identical(ring$x, 10.0)
  expect_equal(10.0^ring$y, exp(1.5), tolerance = 1e-12)
  expect_identical(ring$colour, colours[["main"]])
})

test_that("bars of many intervals stay within a range of widths", {
  result <- estimates()
  for (level in c("10", "20", "30", "40")) {
    result$estimates[[paste0("lower_", level)]] <- 70.0
    result$estimates[[paste0("upper_", level)]] <- 90.0
  }
  widths <- unique(ggplot2::layer_data(plot(result), 4L)$linewidth)
  expect_length(widths, 6L)
  expect_identical(range(widths), c(1.4, 3.2))
})

test_that("a model with one check is drawn without a message", {
  model <- estimates()$models[[1L]]
  model$history <- model$history[1L, ]
  drawn <- plot(model)
  expect_no_message(ggplot2::ggplotGrob(drawn))
  expect_identical(nrow(ggplot2::layer_data(drawn, 2L)), 2L)
})

test_that("long names take several lines", {
  shown <- wrapped(c("a.gen", "file_with_a_name.gen, population 12"))
  expect_identical(shown, c("a.gen", "file_with_a_name.gen,\npopulation 12"))
  long <- "a_file_with_a_very_long_name_to_be_wrapped.gen"
  expect_identical(wrapped(long), "a_file_with_a_very_long_\nname_to_be_wrapped.gen")
})

test_that("numbers on the axes are written out", {
  expect_identical(as_plain_each(c(100000.0, 0.5, NA)), c("100,000", "0.5", ""))
  expect_identical(log_breaks(c(10.0, 2000.0)), c(10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0))
})

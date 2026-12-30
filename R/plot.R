# Plots, in base graphics. Colours: one blue for what is shown, orange for a second line, greys for the rest.
colours <- c(
  main = "#257de0", fill = "#cce3fd", second = "#f47230", text = "#191919", quiet = "#666666", grid = "#e7e7e7"
)

#FIXME_AI
#' Plot estimates of effective population size
#'
#' **AI-written draft, awaiting review.**
#' Draws the posterior of each estimate, one above another, with the median as a
#' point and each credible interval as a line, wider intervals thinner. The
#' heights of the curves are not comparable: each is drawn to the same height.
#' Ne is on a log scale, over the range of the prior. A curve that stops short
#' at an end of its prior was cut off there.
#'
#' With many estimates, use a taller plot.
#'
#' @param x A result of [estimate_ne()].
#' @param xlim Smallest and largest Ne to show: by default the limits of the
#'   prior.
#' @param main,xlab Title of the plot, and of its axis.
#' @param ... Passed to [graphics::title()].
#' @return `x`, invisibly.
#' @seealso `x$posteriors` and `x$mixtures`, described in [estimate_ne()], to
#'   make a plot of your own.
#' @examplesIf file.exists("my_samples.gen") && NeuralNe:::has_neuralne()
#' plot(estimate_ne("my_samples.gen", max_time = 600))
#' @export
plot.ne_estimates <- function(
  x, xlim = NULL, main = "Contemporary effective population size", xlab = "Ne (log scale)", ...
) {
  priors <- lapply(x$models, function(model) model$settings$prior)
  if (is.null(xlim)) {
    xlim <- range(unlist(priors))
  }
  count <- nrow(x$estimates)
  graphics::plot.new()
  graphics::plot.window(xlim, c(0.0, count), log = "x", yaxs = "i")
  draw_axis(1L)
  for (i in seq_len(count)) {
    draw_estimate(x, i, priors[[i]], base = count - i, left = xlim[1L])
  }
  graphics::title(main = main, xlab = xlab, col.main = colours[["text"]], col.lab = colours[["quiet"]], ...)
  return(invisible(x))
}

# One estimate, in the band of height 1 above `base`: its curve, its intervals and its name, from `left`.
draw_estimate <- function(x, i, prior, base, left) {
  found <- x$estimates[i, ]
  bottom <- base + 0.12
  shape <- posterior_curve(x$mixtures[same_estimate(x$mixtures, found), ], prior)
  # With nearly none of the posterior inside the prior there is no curve to speak of.
  if (max(shape$density) > 0.0) {
    height <- bottom + 0.6 * shape$density / max(shape$density)
    graphics::polygon(
      c(shape$ne, rev(shape$ne)), c(height, rep(bottom, length(height))), col = colours[["fill"]], border = NA
    )
    # Not where it is flat along the bottom, which would look like an interval.
    seen <- shape$density > 0.005 * max(shape$density)
    graphics::lines(shape$ne, ifelse(seen, height, NA), col = colours[["main"]])
  }
  shown <- interval_levels(found)
  for (k in seq_along(shown)) {
    ends <- interval_ends(found, shown[k])
    graphics::segments(ends[1L], bottom, ends[2L], bottom, col = colours[["main"]], lwd = 2.0 * k, lend = "butt")
  }
  graphics::points(found$estimate, bottom, pch = 21L, bg = colours[["main"]], col = "white", cex = 1.6)
  widest <- vapply(interval_ends(found, shown[1L]), as_shown, character(1L))
  words <- paste0(
    found$dataset, ": ", as_shown(found$estimate), " (", shown[1L], " % interval ", widest[1L], " to ", widest[2L], ")"
  )
  graphics::text(left, base + 0.86, words, adj = c(0.0, 0.5), cex = 0.85, col = colours[["text"]])
  return(invisible(NULL))
}

# The density of log10 Ne between the prior's limits, up to a factor.
posterior_curve <- function(mixture, prior, points = 512L) {
  log10_ne <- seq(log10(prior[1L]), log10(prior[2L]), length.out = points)
  total <- numeric(points)
  for (k in seq_len(nrow(mixture))) {
    total <- total + mixture$weight[k] * stats::dnorm(log10_ne, mixture$mean[k], mixture$sd[k])
  }
  return(data.frame(ne = 10.0^log10_ne, density = total))
}

# The credible levels of a table of estimates, in percent as its columns name them, widest first.
interval_levels <- function(estimates) {
  found <- sub("^lower_", "", grep("^lower_", names(estimates), value = TRUE))
  return(found[order(as.numeric(found), decreasing = TRUE)])
}

interval_ends <- function(estimate, level) {
  return(c(estimate[[paste0("lower_", level)]], estimate[[paste0("upper_", level)]]))
}

# An axis with a light grid, and numbers written out rather than as 1e+05.
draw_axis <- function(side) {
  at <- graphics::axTicks(side)
  if (side == 1L) {
    graphics::abline(v = at, col = colours[["grid"]])
  } else {
    graphics::abline(h = at, col = colours[["grid"]])
  }
  graphics::axis(
    side, at, vapply(at, as_plain, character(1L), big.mark = ","), las = 1L, tick = FALSE,
    col.axis = colours[["quiet"]]
  )
  return(invisible(NULL))
}

#FIXME_AI
#' Plot the training of a model
#'
#' **AI-written draft, awaiting review.**
#' Draws the loss at each check during training, on the validation data that
#' decide when to stop and on the data being trained on. Lower is better. As in
#' the progress shown while training, it is `exp(loss)` that is drawn, here on a
#' log scale. The model kept is the best one on the validation data, not the
#' last, so a rise at the end does no harm.
#'
#' If the validation loss was still falling when training stopped, a longer
#' `max_time` may give a better model.
#'
#' @param x A model, from [train_ne_model()] or the `models` of a result of
#'   [estimate_ne()].
#' @param main,xlab,ylab Title of the plot, and of its axes.
#' @param ... Passed to [graphics::title()].
#' @return `x`, invisibly.
#' @seealso [diagnostics()] for the numbers.
#' @examplesIf file.exists("my_samples.gen") && NeuralNe:::has_neuralne()
#' plot(train_ne_model("my_samples.gen", max_time = 600)[[1]])
#' @export
plot.ne_model <- function(x, main = "Training", xlab = "Training step", ylab = "exp(loss), log scale", ...) {
  checks <- x$history
  if (!any(is.finite(checks$loss))) {
    abort_neuralne("invalid_input", "This model has no record of its training to plot.")
  }
  kinds <- c(loss = "validation data", training_loss = "training data")
  losses <- exp(as.matrix(checks[names(kinds)]))
  shades <- colours[c("main", "second")]
  graphics::plot.new()
  graphics::plot.window(range(checks$step), range(losses[is.finite(losses) & losses > 0.0]), log = "y")
  draw_axis(1L)
  draw_axis(2L)
  graphics::matlines(checks$step, losses[, rev(names(kinds)), drop = FALSE], col = rev(shades), lty = 1L, lwd = 2.0)
  graphics::legend(
    "topright", kinds, col = shades, lty = 1L, lwd = 2.0, bty = "n", text.col = colours[["text"]]
  )
  graphics::title(
    main = main, xlab = xlab, ylab = ylab, col.main = colours[["text"]], col.lab = colours[["quiet"]], ...
  )
  return(invisible(x))
}

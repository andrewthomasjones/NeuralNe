# Plots, with ggplot2. Colours: one blue for what is shown, orange for a second line, greys for the rest.
colours <- c(
  main = "#257de0", pale = "#cce3fd", mid = "#84b9f3", second = "#f47230", text = "#191919", quiet = "#666666",
  grid = "#e7e7e7"
)

#FIXME_AI
#' Plot estimates of effective population size
#'
#' **AI-written draft, awaiting review.**
#' Draws the posterior of each estimate, one above another, with the median as a
#' point. The darker part of a curve is the widest credible interval, and the
#' line under it shows every interval, narrower ones thicker. The numbers are on
#' the right. Each curve is drawn to the same height, so heights are not
#' comparable. Ne is on a log scale, over the range of the prior: a curve that
#' stops short at an end of its prior was cut off there.
#'
#' With many estimates, use a taller plot.
#'
#' @param x A result of [estimate_ne()].
#' @param ... Not used.
#' @return A ggplot object, which can be changed, as in
#'   `plot(x) + ggplot2::labs(title = "My population")`, and saved with
#'   [ggplot2::ggsave()]. In a loop or a function, `print()` it.
#' @seealso `x$posteriors` and `x$mixtures`, described in [estimate_ne()], to
#'   make a plot of your own.
#' @examples
#' # A result that comes with the package
#' result <- readRDS(system.file("extdata", "estimates.rds", package = "NeuralNe"))
#' plot(result)
#' @importFrom rlang .data
#' @export
plot.ne_estimates <- function(x, ...) {
  shown <- interval_levels(x$estimates)
  rows <- x$estimates
  rows$row <- rev(seq_len(nrow(rows))) # the first on top
  curves <- posterior_curves(x, rows, shown[1L])
  widths <- seq(1.4, 3.2, length.out = length(shown))
  intervals <- do.call(rbind, lapply(seq_along(shown), function(k) {
    ends <- interval_ends(rows, shown[k])
    return(data.frame(row = rows$row, lower = ends[[1L]], upper = ends[[2L]], width = widths[k]))
  }))
  widest <- interval_ends(rows, shown[1L])
  numbers <- paste0(
    as_shown_each(rows$estimate), "\n", as_shown_each(widest[[1L]]), " to ", as_shown_each(widest[[2L]])
  )
  limits <- range(unlist(lapply(x$models, function(model) model$settings$prior)))
  return(
    ggplot2::ggplot() +
      draw_curves(curves) +
      ggplot2::geom_segment(
        ggplot2::aes(.data$lower, .data$row, xend = .data$upper, yend = .data$row, linewidth = .data$width),
        intervals, colour = colours[["main"]]
      ) +
      ggplot2::geom_point(
        ggplot2::aes(.data$estimate, .data$row), rows,
        shape = 21L, size = 3.5, stroke = 1.1, fill = colours[["main"]], colour = "white"
      ) +
      ggplot2::scale_linewidth_identity() +
      ggplot2::scale_x_log10(limits = limits, breaks = log_breaks, labels = as_plain_each, expand = c(0.02, 0.0)) +
      ggplot2::scale_y_continuous(
        breaks = rows$row, labels = wrapped(rows$dataset), limits = c(0.85, nrow(rows) + 0.85), expand = c(0.0, 0.0),
        sec.axis = ggplot2::dup_axis(labels = numbers)
      ) +
      ggplot2::labs(
        title = "Contemporary effective population size", x = expression(N[e] ~ "(log scale)"), y = NULL,
        subtitle = paste0("Posterior, with its median and ", shown[1L], "% credible interval")
      ) +
      plot_theme() +
      ggplot2::theme(
        panel.grid.major.y = ggplot2::element_blank(), axis.title.y.right = ggplot2::element_blank(),
        axis.text.y = ggplot2::element_text(colour = colours[["text"]], vjust = 0.0),
        axis.text.y.right = ggplot2::element_text(colour = colours[["text"]], hjust = 0.0, vjust = 0.0)
      )
  )
}

# Layers for the curves, or none.
draw_curves <- function(curves) {
  if (is.null(curves)) {
    return(NULL)
  }
  area <- ggplot2::aes(.data$ne, ymin = .data$row, ymax = .data$top, group = .data$row)
  outline <- ggplot2::aes(.data$ne, .data$top, group = .data$row)
  return(list(
    ggplot2::geom_ribbon(area, curves, fill = colours[["pale"]]),
    ggplot2::geom_ribbon(area, curves[curves$inside, ], fill = colours[["mid"]]),
    ggplot2::geom_line(outline, curves, colour = colours[["main"]], linewidth = 0.6)
  ))
}

# With less of the posterior than this inside the prior, Python puts the whole estimate at a limit.
nothing_inside <- 1e-9

# The curve of every estimate, each standing on the line of its row, and whether it is inside the interval.
posterior_curves <- function(x, rows, level) {
  return(do.call(rbind, lapply(seq_len(nrow(rows)), function(i) {
    found <- rows[i, ]
    if (1.0 - found$below_prior - found$above_prior < nothing_inside) {
      return(NULL)
    }
    shape <- posterior_curve(x$mixtures[same_estimate(x$mixtures, found), ], x$models[[i]]$settings$prior)
    highest <- max(shape$density)
    ends <- interval_ends(found, level)
    shape$row <- found$row
    shape$top <- found$row + 0.7 * shape$density / highest
    shape$inside <- shape$ne >= ends[[1L]] & shape$ne <= ends[[2L]]
    return(shape[shape$density > 0.002 * highest, ]) # not where it is flat, which would look like an interval
  })))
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

# The lower and the upper ends, a list of two.
interval_ends <- function(estimates, level) {
  return(list(estimates[[paste0("lower_", level)]], estimates[[paste0("upper_", level)]]))
}

# Long names over several lines, so that they leave room for the plot. A file's name may have no spaces.
wrapped <- function(names, width = 24L) {
  return(vapply(names, function(name) {
    rows <- ""
    for (part in regmatches(name, gregexpr("[^ _.-]*[ _.-]+|[^ _.-]+$", name))[[1L]]) {
      last <- length(rows)
      if (nzchar(rows[last]) && nchar(trimws(paste0(rows[last], part))) > width) {
        rows <- c(rows, part)
      } else {
        rows[last] <- paste0(rows[last], part)
      }
    }
    return(paste(trimws(rows), collapse = "\n"))
  }, character(1L), USE.NAMES = FALSE))
}

as_shown_each <- function(values) {
  return(vapply(values, as_shown, character(1L)))
}

# Labels of an axis, where NA is a break outside the limits.
as_plain_each <- function(values) {
  return(ifelse(is.na(values), "", vapply(values, as_plain, character(1L), big.mark = ",")))
}

log_breaks <- function(limits) {
  return(grDevices::axisTicks(log10(limits), log = TRUE, nint = 6L))
}

# What the plots share.
plot_theme <- function() {
  quiet <- ggplot2::element_text(colour = colours[["quiet"]])
  return(
    ggplot2::theme_minimal(base_size = 12.0) +
      ggplot2::theme(
        plot.title = ggplot2::element_text(face = "bold", colour = colours[["text"]]), plot.subtitle = quiet,
        plot.title.position = "plot", axis.title = quiet, axis.text = quiet,
        panel.grid.minor = ggplot2::element_blank(),
        panel.grid.major = ggplot2::element_line(colour = colours[["grid"]], linewidth = 0.3),
        plot.margin = ggplot2::margin(12.0, 12.0, 12.0, 12.0)
      )
  )
}

#FIXME_AI
#' Plot the training of a model
#'
#' **AI-written draft, awaiting review.**
#' Draws the loss at each check during training, on the validation data that
#' decide when to stop and on the data being trained on. Lower is better. As in
#' the progress shown while training, it is `exp(loss)` that is drawn, here on a
#' log scale. The model kept is the best one on the validation data, not the
#' last, so a rise at the end does no harm. A ring marks it. A slightly lower
#' loss can follow it, as a later model must be better by more than 0.001,
#' before `exp()`, to replace it.
#'
#' If the validation loss was still falling when training stopped, a longer
#' `max_time` may give a better model.
#'
#' @param x A model, from [train_ne_model()], [load_ne_model()] or the `models` of a result of
#'   [estimate_ne()].
#' @param ... Not used.
#' @return A ggplot object, as from [plot.ne_estimates()].
#' @seealso [diagnostics()] for the numbers.
#' @examples
#' # A result that comes with the package
#' result <- readRDS(system.file("extdata", "estimates.rds", package = "NeuralNe"))
#' plot(result$models[[1]])
#' @export
plot.ne_model <- function(x, ...) {
  checks <- x$history
  if (!any(is.finite(checks$loss))) {
    abort_neuralne("invalid_input", "This model has no record of its training to plot.")
  }
  kinds <- c("Validation data", "Training data")
  losses <- data.frame(
    step = rep(checks$step, 2L), loss = exp(c(checks$loss, checks$training_loss)),
    kind = factor(rep(kinds, each = nrow(checks)), kinds)
  )
  losses <- losses[is.finite(losses$loss), ]
  joined <- losses[losses$kind %in% names(which(table(losses$kind) > 1L)), ] # one check makes no line
  kept <- losses[losses$kind == kinds[1L] & losses$step %in% x$kept_step, ] # none if Python didn't say
  explained <- paste0("Loss at each check: lower is better", if (nrow(kept)) ". The ring marks the model kept")
  return(
    ggplot2::ggplot(losses, ggplot2::aes(.data$step, .data$loss, colour = .data$kind)) +
      ggplot2::geom_line(data = joined, linewidth = 0.9) +
      ggplot2::geom_point(size = 1.8) +
      ggplot2::geom_point(data = kept, shape = 21L, size = 4.5, stroke = 1.1, show.legend = FALSE) +
      ggplot2::scale_x_continuous(labels = as_plain_each) +
      ggplot2::scale_y_log10(breaks = log_breaks, labels = as_plain_each) +
      ggplot2::scale_colour_manual(values = stats::setNames(colours[c("main", "second")], kinds)) +
      ggplot2::labs(
        title = "Training of the model", subtitle = explained, x = "Training step",
        y = "exp(loss), log scale", colour = NULL
      ) +
      plot_theme() +
      ggplot2::theme(legend.position = "top", legend.justification = "left")
  )
}

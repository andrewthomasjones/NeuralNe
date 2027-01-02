#FIXME_AI
#' Estimate effective population size
#'
#' **AI-written draft, awaiting review.**
#' `estimate_ne()` estimates effective population size (Ne) from genepop files.
#' An NPE model is fitted on simulations that match the data's sample sizes,
#' loci and missing genotypes, then gives a posterior for Ne. The posterior is
#' not cut off at the limits of `prior`: a warning says when a visible part of
#' it lies outside them, or when it has more than one peak.
#'
#' Fitting an NPE model takes up to `max_time` for each population. The model is
#' kept, and used again for data and settings that it suits. If a run is
#' interrupted, the same call continues it.
#'
#' The computing is done in 'Python': run [install_neuralne()] once first.
#'
#' @param files One genepop file or several.
#' @param generations For samples taken over time: when each was taken, in
#'   whole generations, in the order of the files and the populations in them.
#'   Convert from years yourself. Without it, every population is estimated
#'   separately.
#' @param prior Smallest and largest population size to simulate, from 2 to
#'   100000. The posterior of Ne is not cut off there, but is less reliable
#'   outside it, and a warning says when 1 % or more of the posterior lies
#'   beyond either limit. The Ne of a simulated population varies a little
#'   around its size, so set the limits well beyond the values you think
#'   likely. A larger upper limit takes more time and memory.
#' @param markers What the loci are: `"microsatellites"`, `"snps"` or `"auto"`.
#'   `"auto"` goes by a tag in the file's title line, `[microsatellites]` or
#'   `[SNPs]`, and without one by the alleles. If they leave it unclear, an
#'   error asks you to say which they are.
#' @param ci Level of the credible interval, or several levels.
#' @param sampling How samples over time were taken. `"I"`: those sampled could
#'   be among the parents of the next generation. `"II"`: they could not. Choose
#'   one of these if you can. `"unknown"` uses a model that does not look for
#'   relatives between samples, and takes the change in allele frequencies to be
#'   that of `"II"`. If the samples were `"I"`, Ne may then come out too high,
#'   most of all when they are only one to three generations apart.
#' @param missing_cutoff Leave out individuals missing more than this fraction
#'   of their loci.
#' @param missing_range Lowest and highest rate of missing genotypes to fit
#'   over. By default the model is fitted at the data's own rate.
#' @param linkage `"unlinked"`, the number of chromosomes, the lowest and
#'   highest number it may be, or the path of a linkage map: a comma- or
#'   tab-separated file with columns `locus`, `chromosome` and, if known,
#'   `position` in cM, at most 1000. The map must have every locus in the data,
#'   and the model then uses where each one lies. A locus with no chromosome, or
#'   chromosome `NA` or 0, counts as not in the map. Without positions, only
#'   which loci share a chromosome counts, and each chromosome is taken to be
#'   100 cM long.
#' @param maf Leave out loci with a rarer allele below this frequency: by
#'   default 0.05 for SNPs, and no filter for microsatellites.
#' @param min_sample_size Smallest sample size that the model should also cover,
#'   or `"exact"` to fit for the data's own sizes only.
#' @param max_sims Most datasets to simulate for fitting, `NULL` for no limit,
#'   or `"auto"`.
#' @param founders Allele frequencies of the simulated founders:
#'   `"independent"`, or `"coalescent"` for linked loci. Chosen to suit
#'   `linkage` by default.
#' @param max_time Longest fitting time for each population, in seconds, or
#'   `NULL` for no limit. Some datasets are simulated before fitting starts,
#'   which takes extra time: most for microsatellites and linked loci, unless
#'   `max_sims` is a number.
#' @param cores Processor cores to use.
#' @param seed Seed of the simulations and the network, a whole number from 0 to
#'   2147483647. R's own random numbers are neither used nor changed. 1000003
#'   and 1000033 are kept for testing models, and refused.
#' @param training Other fitting options, from [train_control()].
#' @param cache Use a model already fitted with these settings, if one suits
#'   the data? `FALSE` fits again.
#' @param cache_dir Folder for models and simulations: by default
#'   [ne_cache_dir()].
#' @param model Fitted models to use in place of fitting: those of
#'   [train_ne_model()], the `models` of an earlier result, or the folders they
#'   are in. Give one for everything, or one for each estimate. Settings that
#'   describe fitting are then checked, but not used, except that a model
#'   fitted on a linkage map needs the same map as `linkage`.
#' @param check Compare the data with simulations too, as [check_data()] does,
#'   before any fitting? It takes from a second to a few minutes, more with
#'   more loci. If `model` is given, the simulations have that model's settings.
#' @param verbose Show progress?
#' @return A list of class `ne_estimates`, with one estimate for each population
#'   or, if `generations` is given, one in all:
#'   - `estimates`: a data frame with a row for each: the `dataset` and
#'     `population`; `estimate`, the posterior median of Ne; and the ends of
#'     each credible interval, such as `lower_95` and `upper_95`.
#'   - `outside_prior`: a data frame with a row for each estimate: the
#'     `dataset` and `population`, and `below_prior` and `above_prior`, the
#'     shares of the posterior below and above the prior's limits.
#'   - `posteriors`: a data frame of the posterior of Ne in steps of half a
#'     percent, with columns `dataset`, `population`, `probability` and `ne`.
#'   - `mixtures`: a data frame of the posterior as the network gives it, for
#'     log10 Ne. It is a mixture of normal distributions, with a row for the
#'     `weight`, `mean` and `sd` of each.
#'   - `files`: a data frame of the genepop files the data came from.
#'   - `samples`: a data frame with a row for each sample: how many
#'     `individuals` and `loci` were used, and its `generation`. The
#'     `missing_rate` is that of the genotypes used in all samples of the
#'     estimate together, and the `missing_cutoff` the one that was applied.
#'   - `checks`: if `check` was `TRUE`, the data frame that `check_data()` gives.
#'     Else `NULL`.
#'   - `dropped`: two data frames, the `individuals` and the `loci` left out.
#'   - `models`: for each estimate, the model that made it: its `directory`,
#'     whether it was `reused`, the `settings` it was fitted for, its
#'     `calibration` on simulated data, the `history` of its fitting, and the
#'     `stop_reason`. The network kept is the one with the best `loss` in the
#'     `history`, not the last one; differences of 0.001 or less may not count.
#'   - `call`: the call.
#' @seealso [summary()][summary.ne_estimates()] and
#'   [plot()][plot.ne_estimates()] for the result, [diagnostics()] for how well
#'   its models were fitted, and [train_control()] for more fitting options.
#' @examplesIf NeuralNe:::has_neuralne()
#' # Simulated data, of a population with an Ne of about 100
#' file <- system.file("extdata", "simulated.gen", package = "NeuralNe")
#'
#' # With a small model that comes with the package, for these data only
#' model <- system.file("extdata", "model", package = "NeuralNe")
#' estimate_ne(file, model = model)
#'
#' \donttest{
#' # As for data of your own: this fits a model, but far too short a time
#' estimate_ne(file, max_time = 5, cores = 1, cache_dir = tempfile())
#' }
#' @export
estimate_ne <- function(
  files, generations = NULL, prior = c(10.0, 2000.0), markers = "auto", ci = 0.95, sampling = "unknown",
  missing_cutoff = 0.5, missing_range = NULL, linkage = "unlinked", maf = NULL, min_sample_size = "exact",
  max_sims = "auto", founders = NULL, max_time = 3600.0, cores = 2L, seed = 0L, training = train_control(),
  cache = TRUE, cache_dir = NULL, model = NULL, check = FALSE,
  verbose = getOption("NeuralNe.verbose", TRUE)
) {
  arguments <- as_arguments(mget(names(formals())))
  if (verbose && is.null(model)) {
    advise_on_sampling(generations, sampling)
  }
  progress <- if (verbose) show_progress(max_time, show_loss = FALSE)
  value <- call_python("estimate_ne", arguments, on_progress = progress$event, on_wait = progress$wait)
  result <- new_ne_estimates(value, sys.call())
  if (verbose && is.null(model)) {
    say_reused(result)
  }
  return(result)
}

# Before training for samples over time, as the plan decides which network is trained.
advise_on_sampling <- function(generations, sampling) {
  if (length(generations) > 1L && identical(sampling, "unknown")) {
    cli::cli_inform(c(
      i = "{.arg sampling} is {.val unknown}. If you know how the samples were taken, {.val I} or {.val II} is better:
           see {.help NeuralNe::estimate_ne}."
    ))
  }
  return(invisible(NULL))
}

# Say which estimates came from a model that was there, since they then come at once.
say_reused <- function(result) {
  reused <- vapply(result$models, function(each) isTRUE(each$reused), logical(1L))
  for (dataset in result$estimates$dataset[reused]) {
    cli::cli_inform(c(i = "{dataset}: used a model already fitted."))
  }
  return(invisible(NULL))
}

#FIXME_AI
#' Options for fitting an NPE model
#'
#' **AI-written draft, awaiting review.**
#' How the network is fitted, for the `training` argument of [estimate_ne()]
#' and [train_ne_model()].
#' The defaults suit most data.
#'
#' @param network Network size: `"small"`, `"default"` or `"large"`.
#' @param learning_rate Starting learning rate.
#' @param lr_cuts Times the learning rate is cut before a plateau ends fitting.
#' @param lr_factor What each cut multiplies the learning rate by.
#' @param patience Checks without improvement before a cut, or before stopping.
#' @param eval_every Fitting steps between checks on the validation data.
#' @param max_steps Most fitting steps, or `NULL` for no limit but time.
#' @param grad_clip Largest gradient norm, or `NULL` for no limit.
#' @param batch_size Simulated datasets per fitting step.
#' @param n_validation Simulated datasets that decide when to stop.
#' @param n_calibration Simulated datasets kept back to measure accuracy and
#'   coverage.
#' @param augment Changes to simulations that are used again, which leave Ne as
#'   it is: `"flip"`, `"permute"`, both or none.
#' @param device `"cpu"`, `"cuda"` (an NVIDIA graphics card) or `"mps"` (one of
#'   Apple's).
#' @param resume Continue an interrupted run that had the same settings? If
#'   `FALSE`, fitting starts afresh, and nothing is kept to continue it from if
#'   it is interrupted.
#' @return A list of class `ne_train_control`. The options are checked when they
#'   are used.
#' @examples
#' train_control(network = "small", max_steps = 5000)
#' @export
train_control <- function(
  network = "default", learning_rate = 0.001, lr_cuts = 3L, lr_factor = 0.5, patience = 5L, eval_every = 100L,
  max_steps = NULL, grad_clip = 1.0, batch_size = 64L, n_validation = 1024L, n_calibration = 1024L,
  augment = character(), device = "cpu", resume = TRUE
) {
  control <- mget(names(formals()))
  class(control) <- "ne_train_control"
  return(control)
}

#' @export
print.ne_train_control <- function(x, ...) {
  shown <- vapply(x, function(value) if (length(value)) toString(value) else "none", character(1L))
  cat(paste(format(paste0(names(x), ":")), shown), sep = "\n")
  return(invisible(x))
}

# Arguments as Python takes them. Python checks their values, so that both packages have one set of rules.

# given: an exported function's arguments by name, some of which mean something in R only.
as_arguments <- function(given, call = rlang::caller_env()) {
  if ("verbose" %in% names(given) && !rlang::is_bool(given$verbose)) {
    abort_neuralne("invalid_input", "{.arg verbose} must be `TRUE` or `FALSE`.", call)
  }
  if ("check" %in% names(given)) {
    if (!rlang::is_bool(given$check)) {
      abort_neuralne("invalid_input", "{.arg check} must be `TRUE` or `FALSE`.", call)
    }
    if (!given$check) {
      given$check <- NULL # neuralne 0.1.0a1 does not know it
    }
  }
  convert <- list(
    files = function(value) as_files(value, "files", call), training = function(value) as_training(value, call),
    cache_dir = function(value) as_cache_dir(value, call), model = function(value) model_folders(value, call),
    linkage = function(value) if (is.character(value)) path.expand(value) else value
  )
  for (name in intersect(names(convert), names(given))) {
    given[name] <- list(convert[[name]](given[[name]])) # in a list, or a NULL would remove it
  }
  return(given[names(given) != "verbose"])
}

as_files <- function(files, name, call = rlang::caller_env()) {
  if (!is.character(files) || length(files) == 0L || anyNA(files)) {
    abort_neuralne("invalid_input", "{.arg {name}} must be the path of a file, or several.", call)
  }
  return(path.expand(files))
}

as_training <- function(training, call = rlang::caller_env()) {
  if (!inherits(training, "ne_train_control")) {
    abort_neuralne("invalid_input", "{.arg training} must come from {.fn train_control}.", call)
  }
  return(unclass(training))
}

as_cache_dir <- function(cache_dir, call = rlang::caller_env()) {
  if (is.null(cache_dir)) {
    return(ne_cache_dir())
  }
  if (!rlang::is_string(cache_dir) || !nzchar(cache_dir)) {
    abort_neuralne("invalid_input", "{.arg cache_dir} must be the path of one folder.", call)
  }
  return(path.expand(cache_dir))
}

# The folders of models, given as folders, as one model or as a list of either.
model_folders <- function(model, call = rlang::caller_env()) {
  if (is.null(model)) {
    return(NULL)
  }
  if (inherits(model, "ne_model")) {
    return(model$directory)
  }
  folders <- if (is.list(model)) unlist(lapply(model, model_folders, call = call)) else model
  if (!is.character(folders) || length(folders) == 0L || anyNA(folders)) {
    abort_neuralne("invalid_input", c(
      "{.arg model} must be fitted models, or the folders they are in.",
      i = "For those of an earlier result {.code x}, use {.code x$models}."
    ), call)
  }
  return(path.expand(folders))
}

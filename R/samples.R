#FIXME_AI
#' Read a genepop file
#'
#' **AI-written draft, awaiting review.**
#' `read_genepop()` reads a genepop file with every individual and locus, as
#' NeuralNe sees them. [estimate_ne()] reads files itself, so this is only for
#' looking at the data.
#'
#' @param path The file.
#' @inheritParams estimate_ne
#' @return A list of class `ne_samples`:
#'   - `genotypes`: a list with an array for each population in the file, of
#'     whole numbers by individual, locus and copy: the codes of the alleles,
#'     `NA` where missing.
#'   - `individuals`: a list with their names, for each population.
#'   - `loci`: their names.
#'   - `markers`: `"snps"` or `"microsatellites"`.
#'   - `generations`: when each sample was taken. Always empty here, as a
#'     genepop file does not say; [simulate_pop()] fills it.
#'   - `path`: the file.
#' @seealso [write_genepop()] to save samples that you changed, and
#'   [simulate_pop()] to make a file to try.
#' @examplesIf NeuralNe:::has_neuralne()
#' file <- system.file("extdata", "simulated.gen", package = "NeuralNe")
#' read_genepop(file)
#' @export
read_genepop <- function(path, markers = "auto") {
  path <- as_path(path)
  value <- call_python("read_genepop", list(path = path, markers = markers))
  return(new_ne_samples(value))
}

#FIXME_AI
#' Write samples to a genepop file
#'
#' **AI-written draft, awaiting review.**
#' `write_genepop()` saves samples as a genepop file, with a population for
#' each, so that data can be read, changed and then given to [estimate_ne()].
#'
#' To leave out individuals or loci, take them out of `genotypes`, and their
#' names out of `individuals` or `loci`. The arrays carry these names too, as
#' their `dimnames`, and samples in which the two differ are refused. So to
#' rename or reorder, change both. An array without `dimnames` is taken to be in
#' the order of `individuals` and `loci`. When you subset an array of genotypes,
#' add `drop = FALSE`, so that it stays one if a single individual or locus is
#' left.
#'
#' @param x Samples, from [read_genepop()] or [simulate_pop()], changed or not.
#' @param path File to write. One that exists is replaced.
#' @return The path, invisibly. A genepop file does not say when samples were
#'   taken, so `x$generations` is not saved.
#' @examplesIf NeuralNe:::has_neuralne()
#' samples <- simulate_pop(ne = 100, sample_size = 20, n_loci = 50)
#'
#' # Without the first individual
#' samples$genotypes[[1]] <- samples$genotypes[[1]][-1, , , drop = FALSE]
#' samples$individuals[[1]] <- samples$individuals[[1]][-1]
#' file <- tempfile(fileext = ".gen")
#' write_genepop(samples, file)
#' read_genepop(file)
#' @export
write_genepop <- function(x, path) {
  path <- as_path(path)
  if (!inherits(x, "ne_samples")) {
    abort_neuralne("invalid_input", "{.arg x} must come from {.fn read_genepop} or {.fn simulate_pop}.")
  }
  if (is.null(x$genotypes)) {
    abort_neuralne("invalid_input", "{.arg x} must have genotypes.")
  }
  individuals <- unname(lapply(x$individuals, as.character))
  loci <- as.character(x$loci)
  if (anyNA(c(loci, unlist(individuals)))) {
    abort_neuralne("invalid_input", "The names in {.code x$individuals} and {.code x$loci} can't be {.code NA}.")
  }
  if (length(x$genotypes) != length(individuals)) {
    abort_neuralne("invalid_input", "{.code x$genotypes} and {.code x$individuals} must have as many samples.")
  }
  arguments <- list(
    path = path,
    genotypes = unname(
      Map(as_codes, x$genotypes, individuals, MoreArgs = list(loci = loci, call = rlang::current_env()))
    ),
    # I() keeps a single name a list in JSON.
    individuals = lapply(individuals, I), loci = I(loci), markers = x$markers
  )
  return(invisible(call_python("write_genepop", arguments)))
}

# The way back from as_genotypes(): in JSON an array is nested by its first dimension, as Python has it.
as_codes <- function(sample, individuals, loci, call) {
  if (!is.numeric(sample) || length(dim(sample)) != 3L || dim(sample)[3L] != 2L) {
    abort_neuralne("invalid_input", c(
      "Each of {.code x$genotypes} must be an array of numbers by individual, locus and copy.",
      i = "Subset one with {.code drop = FALSE} to keep it an array."
    ), call)
  }
  # Names are not sent with the genotypes, so if these were out of step the data would be saved under wrong ones.
  if (!fits_names(rownames(sample), individuals) || !fits_names(colnames(sample), loci)) {
    abort_neuralne("invalid_input", c(
      "The names in {.code x$genotypes} must be those in {.code x$individuals} and {.code x$loci}, in the same order.",
      i = "What is left out, reordered or renamed in one must be in the other too."
    ), call)
  }
  sample[is.na(sample)] <- 0L
  return(unname(sample))
}

# An array made by the user may have no names.
fits_names <- function(own, wanted) {
  return(is.null(own) || identical(own, wanted))
}

#FIXME_AI
#' Simulate samples from a population of known size
#'
#' **AI-written draft, awaiting review.**
#' `simulate_pop()` makes data to try things on: samples of genotypes from a
#' population whose effective size is known.
#'
#' @param ne Population size to simulate, from 2 to 100000. Half are female and
#'   half male, so an odd number is rounded up. The realized Ne varies a little
#'   around it.
#' @param sample_size Individuals sampled, or a number for each sample over
#'   time.
#' @param n_loci Loci, all of them variable in the sample.
#' @param generations When each sample is taken, in whole generations, for
#'   samples over time.
#' @param sampling `"I"` if those sampled can be among the next generation's
#'   parents, `"II"` if not.
#' @param markers What to simulate: `"snps"`, or `"microsatellites"`, whose
#'   number of alleles is left to chance.
#' @param missing_rate Chance that a genotype is missing. A SNP missing in more
#'   than half of a sample is replaced by another, so with high rates the
#'   simulated data miss somewhat less than this.
#' @param linkage `"unlinked"`, the number of chromosomes, or the lowest and
#'   highest number to draw it from.
#' @param maf Lowest frequency of a locus's rarer allele: by default 0.05 for
#'   SNPs.
#' @param seed Seed of the simulation, a whole number from 0 to 2147483647. R's
#'   own random numbers are neither used nor changed. 1000003 and 1000033 are
#'   kept for testing models, and refused.
#' @param verbose Show a progress bar?
#' @return A list of class `ne_samples`, as [read_genepop()] gives, and in it
#'   also `target_ne`, the size asked for, and `realized_ne`, the Ne of the
#'   population that was simulated, which is what an estimate should recover.
#' @seealso [write_genepop()] to save the samples.
#' @examplesIf NeuralNe:::has_neuralne()
#' simulate_pop(ne = 100, sample_size = 20, n_loci = 50)
#' @export
simulate_pop <- function(
  ne, sample_size, n_loci, generations = NULL, sampling = "I", markers = "snps",
  missing_rate = 0.0, linkage = "unlinked", maf = NULL, seed = 0L,
  verbose = getOption("NeuralNe.verbose", TRUE)
) {
  absent <- c(ne = missing(ne), sample_size = missing(sample_size), n_loci = missing(n_loci))
  if (any(absent)) {
    abort_neuralne("invalid_input", "{.arg {names(absent)[absent]}} must be given.")
  }
  if (!rlang::is_bool(verbose)) {
    abort_neuralne("invalid_input", "{.arg verbose} must be `TRUE` or `FALSE`.")
  }
  arguments <- mget(names(formals()))
  arguments$verbose <- NULL
  waiting <- if (verbose) show_spinner("simulating samples")
  if (verbose) {
    on.exit(waiting$done(), add = TRUE)
  }
  value <- call_python("simulate_pop", arguments, on_wait = waiting$wait)
  return(new_ne_samples(value))
}

as_path <- function(path, call = rlang::caller_env()) {
  if (!rlang::is_string(path) || !nzchar(path)) {
    abort_neuralne("invalid_input", "{.arg path} must be the path of one file.", call)
  }
  return(path.expand(path))
}

new_ne_samples <- function(value) {
  individuals <- lapply(value$individuals, as.character)
  loci <- as.character(value$loci)
  result <- list(
    genotypes = if (!is.null(value$genotypes)) {
      Map(as_genotypes, value$genotypes, individuals, MoreArgs = list(loci = loci))
    },
    individuals = individuals, loci = loci, markers = value$markers,
    generations = as_numbers(value$generations, integer(1L)), path = value$path,
    # neuralne 0.1.0a3 and older sent the target as `ne`.
    target_ne = if (length(value$target_ne)) value$target_ne else value$ne,
    realized_ne = value$realized_ne
  )
  result <- result[!vapply(result, is.null, logical(1L))]
  class(result) <- "ne_samples"
  return(result)
}

# From Python's lists in lists, by individual, then locus, then copy, the last of which runs fastest.
as_genotypes <- function(sample, individuals, loci) {
  codes <- as.integer(unlist(sample))
  codes[codes == 0L] <- NA_integer_
  codes <- array(codes, c(2L, length(loci), length(individuals)))
  codes <- aperm(codes, 3L:1L)
  dimnames(codes) <- list(individuals, loci, NULL)
  return(codes)
}

# As people write it.
as_marker_name <- function(markers) {
  return(sub("snps", "SNPs", markers, fixed = TRUE))
}

#' @export
print.ne_samples <- function(x, ...) {
  sizes <- lengths(x$individuals)
  markers <- as_marker_name(x$markers)
  cat(
    length(x$loci), " ", if (length(x$loci) == 1L) sub("s$", "", markers) else markers, " in ", length(sizes),
    if (length(sizes) == 1L) " sample of " else " samples of ", toString(sizes),
    if (identical(sizes, 1L)) " individual\n" else " individuals\n", sep = ""
  )
  if (length(x$generations)) {
    cat("Generations: ", toString(x$generations), "\n", sep = "")
  }
  if (!is.null(x$realized_ne)) {
    sizes <- vapply(c(x$target_ne, round(x$realized_ne, 1L)), as_plain, character(1L), big.mark = ",")
    cat("Simulated: target Ne ", sizes[1L], ", realized as ", sizes[2L], "\n", sep = "")
  }
  if (!is.null(x$path)) {
    cat("File: ", x$path, "\n", sep = "")
  }
  return(invisible(x))
}

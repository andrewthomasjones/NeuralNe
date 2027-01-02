#FIXME_AI
#' Compare data with the simulations a model would learn from
#'
#' **AI-written draft, awaiting review.**
#' An estimate is only as good as the match between the data and the
#' simulations. `check_data()` simulates data like yours and shows where yours
#' fall among them. It needs no fitted model, and takes about a minute or less.
#'
#' Several statistics are compared, so one or two outside the range are common
#' even when nothing is wrong. Many outside, or one far outside, suggest that
#' the data don't suit the model's assumptions, or that a setting is wrong.
#'
#' @inheritParams estimate_ne
#' @param n Datasets to simulate.
#' @param seed Seed of the simulations, a whole number from 0 to 2147483647.
#'   1000003 and 1000033 are kept for testing models, and refused.
#' @return A data frame with a row for each statistic of each dataset: the
#'   `dataset`, the `population` (its number in the file, or `NA` for samples
#'   over time), the `statistic`, its `observed` value, the 1, 5, 50, 95 and
#'   99 % quantiles of the simulations (`q01` to `q99`), the `fraction_below`
#'   (of the simulations, with ties counting half), and whether the value is
#'   `outside` them. With two or more samples, the number of the sample, or of
#'   the two compared, follows the name of the statistic, as in `he[1]` and
#'   `fb[1-2]`; a single sample's statistics have no number:
#'   - `he`, `ho`: expected and observed heterozygosity; `fis`: 1 - ho / he
#'   - `missing`: share of genotypes missing
#'   - `maf`: mean frequency of the rarer allele (SNPs)
#'   - `r2`: linkage disequilibrium between loci (SNPs)
#'   - `het_only`: share of loci whose rarer allele is oddly never homozygous
#'     (SNPs)
#'   - `alleles`: alleles per locus (microsatellites)
#'   - `fb`: change in allele frequencies between samples (SNPs)
#'   - `kin`: closest relationship to the earlier sample, on average (SNPs)
#' @examplesIf NeuralNe:::has_neuralne()
#' file <- system.file("extdata", "simulated.gen", package = "NeuralNe")
#' check_data(file)
#' @export
check_data <- function(
  files, generations = NULL, prior = c(10.0, 2000.0), markers = "auto", sampling = "unknown",
  missing_cutoff = 0.5, missing_range = NULL, linkage = "unlinked", maf = NULL, founders = NULL, n = 200L,
  seed = 0L
) {
  arguments <- as_arguments(mget(names(formals()))) # before Python is looked for, as R would not by itself
  return(as_check_table(call_python("check_data", arguments)))
}

# The table as Python sends it, by column. `estimate_ne()` gets it without the dataset and population.
as_check_table <- function(value) {
  kinds <- list(
    dataset = character(1L), population = integer(1L), statistic = character(1L), outside = logical(1L)
  )
  columns <- lapply(stats::setNames(nm = names(value)), function(name) {
    kind <- if (name %in% names(kinds)) kinds[[name]] else numeric(1L)
    return(if (is.numeric(kind)) as_numbers(value[[name]], kind) else vapply(value[[name]], identity, kind))
  })
  return(as.data.frame(columns))
}

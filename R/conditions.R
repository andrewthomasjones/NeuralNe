#FIXME_AI
#' Kinds of warnings and errors
#'
#' **AI-written draft, awaiting review.**
#' Every warning and error of NeuralNe has a class for what it is about, so that
#' a script can deal with some and not others. The wording of a message can
#' change, but its class stays the same.
#'
#' @section Warnings:
#' All have the class `NeuralNe_warning`, and one of these:
#'
#' - `NeuralNe_warning_all_biallelic`: said to be microsatellites, but no locus
#'   has more than two alleles
#' - `NeuralNe_warning_alleles_lumped`: a locus has more alleles than the model
#'   was trained for
#' - `NeuralNe_warning_cache_damaged`: a saved model, simulations or unfinished
#'   training could not be read
#' - `NeuralNe_warning_cache_unwritable`: the cache could not be written to, or
#'   cleared
#' - `NeuralNe_warning_fewer_alleles`: a locus has fewer alleles than the model
#'   was trained for
#' - `NeuralNe_warning_few_homozygotes`: far fewer SNP genotypes are homozygous
#'   than random mating would give
#' - `NeuralNe_warning_individuals_dropped`: individuals were left out for
#'   missing genotypes
#' - `NeuralNe_warning_loci_dropped`: loci were left out, as they don't vary or
#'   have a rare allele below the filter
#' - `NeuralNe_warning_marker_tag_ignored`: the file's tag and `markers` disagree
#'   about what the loci are
#' - `NeuralNe_warning_missing_rate_outside_model`: more or fewer genotypes are
#'   missing than the model expects
#' - `NeuralNe_warning_missing_rate_rounded`: so few genotypes are missing that
#'   the model ignores it
#' - `NeuralNe_warning_no_change_statistic`: the data check has no statistic for
#'   change between samples
#' - `NeuralNe_warning_posterior_not_unimodal`: the posterior has more than one
#'   peak, so the estimate is less certain
#' - `NeuralNe_warning_posterior_outside_prior`: part of the posterior lies
#'   outside the prior's limits
#' - `NeuralNe_warning_simulations_skipped`: some datasets could not be
#'   simulated, and were left out
#' - `NeuralNe_warning_slow_simulation`: training had to wait for simulations
#' - `NeuralNe_warning_training_cut_short`: training reached a limit before its
#'   loss levelled off
#' - `NeuralNe_warning_training_resumed`: an interrupted training run was
#'   continued
#'
#' A warning also holds its `code` (the class without `NeuralNe_warning_`), and
#' the `label` and `population` of the data that it is about, if any.
#'
#' @section Errors:
#' All have the class `NeuralNe_error`, and one of these:
#'
#' - `NeuralNe_error_file_error`: a file could not be read or written
#' - `NeuralNe_error_file_not_found`: a file does not exist
#' - `NeuralNe_error_install`: the 'Python' package could not be installed
#' - `NeuralNe_error_internal`: anything else, most likely a mistake in NeuralNe
#' - `NeuralNe_error_interrupted`: the run was stopped
#' - `NeuralNe_error_invalid_input`: the data or a setting can't be used
#' - `NeuralNe_error_no_python`: the 'Python' that NeuralNe needs is not there
#' - `NeuralNe_error_out_of_memory`: there was not enough memory
#' - `NeuralNe_error_simulation_failed`: no data like these could be simulated
#' - `NeuralNe_error_stopped`: 'Python' ended without an answer, perhaps for lack
#'   of memory
#' - `NeuralNe_error_version_mismatch`: the versions of NeuralNe and of its
#'   'Python' package can't work together
#' - `NeuralNe_error_worker_stopped`: a process that simulates data stopped,
#'   perhaps for lack of memory
#'
#' An error also holds its `code`, the class without `NeuralNe_error_`.
#'
#' @seealso [tryCatch()] and [withCallingHandlers()], which deal with conditions
#'   by their class.
#' @examples
#' # Go on after a mistake in a setting, but not after any other error
#' tryCatch(
#'   simulate_pop(ne = 100),
#'   NeuralNe_error_invalid_input = function(error) message("Left out: ", conditionMessage(error))
#' )
#' @name NeuralNe_conditions
NULL

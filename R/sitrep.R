#FIXME_AI
#' See what NeuralNe is using
#'
#' **AI-written draft, awaiting review.**
#' Shows the versions of NeuralNe and of its 'Python' package, which 'Python' is
#' used, whether it works and whether it should be updated, and where models are
#' kept. Nothing is installed or changed. Include what it shows when you report a problem.
#'
#' @return A list, invisibly: `version` of NeuralNe, `python` (its path, or
#'   `NULL`), whether that is one of your `own`, `versions` of 'Python' and its
#'   packages, whether it `works`, the `problem` if not, and `cache_dir`.
#' @seealso [install_neuralne()]
#' @examplesIf NeuralNe:::has_neuralne()
#' neuralne_sitrep()
#' @export
neuralne_sitrep <- function() {
  python <- find_python()
  found <- list(
    version = as.character(utils::packageVersion("NeuralNe")), python = python,
    own = !is.null(getOption("NeuralNe.python")), versions = character(), works = FALSE, problem = NULL,
    cache_dir = ne_cache_dir()
  )
  if (has_neuralne()) {
    answer <- look_at_python(python)
    found[names(answer)] <- answer
  } else {
    found$problem <- if (found$own) "there is no such file" else "not installed"
  }
  show_sitrep(found)
  return(invisible(found))
}

# The versions in a Python, and what is wrong with it if anything is.
look_at_python <- function(python) {
  ask <- paste(
    "import platform; from importlib.metadata import version",
    "print('python', platform.python_version())",
    "print('neuralne', version('neuralne'))", "print('torch', version('torch'))",
    sep = "\n"
  )
  packages <- run_python(python, c("-c", ask))
  said <- strsplit(packages$stdout, "\r?\n")[[1L]]
  versions <- stats::setNames(sub("^[^ ]* ", "", said), sub(" .*$", "", said))
  sums <- if (packages$status == 0L) run_python(python, c("-c", python_sums)) else packages
  started <- if (sums$status == 0L) run_python(python, c("-m", "neuralne", "--version")) else sums
  problem <- if (started$status != 0L) {
    last_line(started$stderr)
  } else if (!speaks_our_format(started$stdout)) {
    paste("neuralne", versions["neuralne"], "does not work with this version of NeuralNe")
  }
  return(list(versions = versions, works = is.null(problem), problem = problem))
}

show_sitrep <- function(found) {
  origin <- if (found$own) "named by {.code options(NeuralNe.python = )}" else "from {.fn install_neuralne}"
  versions <- paste(names(found$versions), found$versions)
  facts <- c(
    if (is.null(found$python)) "Python: none" else paste0("Python: {.path {found$python}}, ", origin),
    if (length(versions)) "Versions: {versions}",
    "Models are kept in {.path {found$cache_dir}}"
  )
  verdict <- if (found$works) {
    c(
      v = "The Python package works.",
      "!" = if (is_older(found$versions[["neuralne"]], python_release)) {
        paste("But it is older than the one NeuralNe is made for, so some things won't work.", update_hint())
      }
    )
  } else {
    c(
      x = paste0("The Python package can't be used: ", as_text(found$problem), "."),
      i = if (!found$own) "Run {.run NeuralNe::install_neuralne()}."
    )
  }
  cli::cli_inform(c(
    "NeuralNe {found$version}, made for {.pkg neuralne} {python_release}",
    stats::setNames(facts, rep("*", length(facts))), verdict
  ))
  return(invisible(NULL))
}

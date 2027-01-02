# Check that README.md is what README.Rmd renders to.
# Usage, from the root of the repository: Rscript .github/scripts/check-readme.R path/to/python
# The path is used as given, since a link leads out of its environment.
given <- commandArgs(trailingOnly = TRUE)
stopifnot(length(given) == 1L, nzchar(given[1L]))
python <- given[1L]
if (!startsWith(python, "/") && !grepl("^[A-Za-z]:", python)) {
  python <- file.path(getwd(), python)
}
stopifnot(file.exists(python))
Sys.setenv(NOT_CRAN = "true", R_USER_CACHE_DIR = tempfile("cache-"))
options(NeuralNe.python = python)
pkgload::load_all(quiet = TRUE)

out <- tempfile("readme-")
dir.create(out)
rendered <- rmarkdown::render(
  "README.Rmd",
  output_file = "README.md", output_dir = out, intermediates_dir = out,
  knit_root_dir = normalizePath("."), envir = new.env(parent = globalenv()), quiet = TRUE
)
same <- identical(
  readLines("README.md", encoding = "UTF-8", warn = FALSE),
  readLines(rendered, encoding = "UTF-8", warn = FALSE)
)
if (!same) {
  stop("README.md is not what README.Rmd renders to: run devtools::build_readme() and commit both.")
}
message("check-readme: README.md matches README.Rmd")

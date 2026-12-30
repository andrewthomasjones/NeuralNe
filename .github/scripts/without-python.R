# Run the tests and examples as CRAN does, where nothing may start Python, download it or write to the
# user's folders. Python and what installs it are replaced by programs that leave a mark, and the
# folders that R gives a package are watched. A program started by its full path, a download by R itself
# and a file written elsewhere are not seen. Not for Windows.
# Usage, from the root of the repository: Rscript .github/scripts/without-python.R
folder <- tempfile("without-")
marks <- file.path(folder, "started")
programs <- file.path(folder, "bin")
dir.create(programs, recursive = TRUE)
for (program in c("python", "python3", "uv", "uvx", "pip", "pip3", "conda")) {
  path <- file.path(programs, program)
  writeLines(c("#!/bin/sh", paste0("echo \"", program, " $*\" >>'", marks, "'"), "exit 1"), path)
  Sys.chmod(path, "755")
}
user <- file.path(folder, "user")
Sys.setenv(
  PATH = paste(programs, Sys.getenv("PATH"), sep = ":"), NOT_CRAN = "false", R_USER_CACHE_DIR = user,
  R_USER_DATA_DIR = user, R_USER_CONFIG_DIR = user
)
stopifnot(identical(unname(Sys.which("python3")), file.path(programs, "python3")))
pkgload::load_all(quiet = TRUE)

testthat::test_local(reporter = "summary", load_package = "none", stop_on_failure = TRUE)
for (page in list.files("man", "[.]Rd$", full.names = TRUE)) {
  pkgload::run_example(page, run_donttest = TRUE, quiet = TRUE)
}

if (file.exists(marks)) {
  stop("Started, as nothing may on CRAN: ", toString(readLines(marks)))
}
left <- list.files(user, recursive = TRUE)
if (length(left)) {
  stop("Written to the user's folders: ", toString(left))
}
message("without-python: nothing was started or written")

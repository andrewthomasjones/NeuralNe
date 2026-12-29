# renv keeps local work on renv.lock's versions. CI installs the latest CRAN versions instead
# (AGENTS.md §3), so there this only passes on to the user profile it would otherwise hide, where
# r-lib/actions/setup-r sets the CRAN mirror.
if (!nzchar(Sys.getenv("CI"))) {
  source("renv/activate.R")
} else if (file.exists("~/.Rprofile")) {
  source("~/.Rprofile")
}

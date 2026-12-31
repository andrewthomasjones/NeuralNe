# Never run: renv reads this file to put the development tools in renv.lock. They aren't in
# DESCRIPTION because the package itself doesn't use them. renv finds lintr through .lintr, and
# testthat and withr through DESCRIPTION.
library(covr)
library(devtools)
library(pkgdown)
library(roxygen2)

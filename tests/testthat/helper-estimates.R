# A result of two estimates, one of them from samples over time.
estimates <- function() {
  value <- jsonlite::fromJSON(testthat::test_path("fixtures", "estimates.json"), simplifyVector = FALSE)
  return(new_ne_estimates(value, quote(estimate_ne("simulated.gen"))))
}

# Install Python with install_neuralne(), as a user would, and estimate Ne with it. The tests use a
# stand-in for the installer, so only this shows whether the release on PyPI installs and works.
# Needs NeuralNe installed. Usage: Rscript .github/scripts/try-install.R

library(NeuralNe)

python <- install_neuralne(ask = FALSE)
said <- system2(python, c("-I", "-m", "neuralne", "--version"), stdout = TRUE)
message(said)
stopifnot(identical(sub(" .*", "", said), NeuralNe:::python_release))

# From R's own temporary folder, so that nothing in the repository can be used by mistake.
setwd(tempdir())
data <- list(ne = 100L, sample_size = 10L, n_loci = 40L, path = "small.gen")
invisible(NeuralNe:::call_python("simulate_pop", data))
result <- estimate_ne(
  "small.gen", max_time = 600L, training = train_control(network = "small", max_steps = 200L), cache_dir = "models",
  check = TRUE
)
print(result)
# That there is an estimate, not that it is a good one: any would be within the prior's limits.
estimate <- result$estimates$estimate
stopifnot(length(estimate) == 1L, is.finite(estimate), nrow(result$checks) > 0L)
message("try-install: NeuralNe installs its Python and estimates")

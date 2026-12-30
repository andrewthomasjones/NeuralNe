# Install Python with install_neuralne(), as a user would, and estimate Ne with it. The tests use a
# stand-in for the installer, so only this shows whether the release on PyPI installs and works.
# Needs NeuralNe installed. Usage: Rscript .github/scripts/try-install.R

library(NeuralNe)

python <- install_neuralne(ask = FALSE)
said <- system2(python, c("-I", "-m", "neuralne", "--version"), stdout = TRUE)
message(said)
stopifnot(grepl(NeuralNe:::python_release, said, fixed = TRUE))

# From R's own temporary folder, so that nothing in the repository can be used by mistake.
setwd(tempdir())
data <- list(ne = 100L, sample_size = 10L, n_loci = 40L, path = "small.gen")
invisible(NeuralNe:::call_python("simulate_pop", data))
result <- estimate_ne(
  "small.gen", max_time = 600L, training = train_control(network = "small", max_steps = 200L), cache_dir = "models"
)
print(result)
estimate <- result$estimates$estimate
stopifnot(length(estimate) == 1L, estimate >= 10.0, estimate <= 2000.0) # the limits of the prior
message("try-install: NeuralNe installs its Python and estimates")

# Makes the example data, model and result in inst/extdata/. Run it from the root of the repository, from
# committed code, as the model records the commit. It takes up to about ten minutes:
#   Rscript inst/scripts/example.R path/to/python
# Python must have the version of neuralne that the package is made for. The data come out the same each time.
# The model may differ a little, and more on a machine so slow that training ends at max_time.
# This comes with the package as the source of model.pt, which holds nothing but the network's weights.

# As given, since a link leads out of its environment.
withr::local_options(NeuralNe.python = commandArgs(trailingOnly = TRUE)[1L], .local_envir = globalenv())
pkgload::load_all(quiet = TRUE)

folder <- file.path("inst", "extdata")
data <- file.path(folder, "simulated.gen")
simulated <- simulate_pop(ne = 100L, sample_size = 40L, n_loci = 300L, seed = 1L)
print(simulated)
write_genepop(simulated, data)

cache <- tempfile("cache-")
trained <- train_ne_model(
  data, prior = c(10.0, 1000.0), max_time = 600L, training = train_control(network = "small"), cache_dir = cache
)[[1L]]
model <- file.path(folder, "model")
dir.create(model, showWarnings = FALSE)
file.copy(file.path(trained$directory, c("meta.json", "model.pt")), model, overwrite = TRUE)

# What machine it was trained on is nobody's business, and would only make the package larger.
record <- file.path(model, "meta.json")
meta <- jsonlite::fromJSON(record, simplifyVector = FALSE)
meta$environment <- stats::setNames(list(), character())
writeLines(jsonlite::toJSON(meta, auto_unbox = TRUE, null = "null", digits = I(17L), pretty = TRUE), record)

result <- estimate_ne(data, model = model, cache_dir = cache, check = TRUE)
print(result)
print(diagnostics(result))
# Paths of the machine it was made on would mean nothing to others.
result$files$file <- basename(data)
result$models[[1L]]$directory <- basename(model)
result$call <- quote(estimate_ne("simulated.gen", model = "model", check = TRUE))
saveRDS(result, file.path(folder, "estimates.rds"), version = 2L)

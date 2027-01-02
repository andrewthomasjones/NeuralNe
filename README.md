
<!-- README.md is generated from README.Rmd. Please edit that file -->

# NeuralNe

<!-- badges: start -->

[![Weekly checks](https://github.com/andrewthomasjones/NeuralNe/actions/workflows/weekly.yml/badge.svg?branch=main)](https://github.com/andrewthomasjones/NeuralNe/actions/workflows/weekly.yml)
[![PyPI](https://img.shields.io/pypi/v/neuralne)](https://pypi.org/project/neuralne/)
[![R coverage](https://img.shields.io/codecov/c/github/andrewthomasjones/NeuralNe?flag=r&label=R%20coverage)](https://app.codecov.io/gh/andrewthomasjones/NeuralNe)
[![Python coverage](https://img.shields.io/codecov/c/github/andrewthomasjones/NeuralNe?flag=python&label=Python%20coverage)](https://app.codecov.io/gh/andrewthomasjones/NeuralNe)
[![License: GPL (\>= 3)](https://img.shields.io/badge/license-GPL%20(%3E%3D%203)-blue)](https://www.gnu.org/licenses/gpl-3.0)
<!-- badges: end -->

> **AI-written draft, awaiting review.**

NeuralNe estimates effective population size (Ne) from genepop files by neural
posterior estimation. It trains a neural network on simulated populations that match your data's
sample sizes, loci and missing genotypes. The network then gives a posterior for Ne, with credible
intervals.

It takes SNPs or microsatellites, from one sample or from several taken over time.

It is an R package. The computing is done by a Python package, `neuralne`, which can also be
[used on its own](https://github.com/andrewthomasjones/NeuralNe/tree/main/python).

**Status:** early development, for trying out. Results and names can still change, so don't rely on
it for published work yet.

## Install

NeuralNe needs R 4.2 or later. Install it from GitHub:

<!-- not run -->

``` r
# install.packages("pak")
pak::pak("andrewthomasjones/NeuralNe")
```

Then install the Python package, once. It downloads 230 to 380 MB and takes 1 to 1.3 GB on disk, in
a folder that only NeuralNe uses. You need no Python of your own, and any that you have is left alone.

<!-- not run -->

``` r
NeuralNe::install_neuralne()
```

If something doesn't work, `NeuralNe::neuralne_sitrep()` shows what is installed and where.

- **Macs with Intel processors** can't run it, because PyTorch no longer supports them.
- **Ubuntu 22.04** comes with an older R: get a newer one
  [from CRAN](https://cran.r-project.org/bin/linux/ubuntu/).
- **R 4.2 on Windows or macOS** may have to build some packages from source. That needs
  [Rtools](https://cran.r-project.org/bin/windows/Rtools/) on Windows, and Apple's command line
  tools on macOS (`xcode-select --install`).
- **An R without the recommended packages**, as some Linux systems install it, needs those from the
  system too: on Debian and Ubuntu, `sudo apt install r-recommended`.

## Quick start

The package comes with simulated data, of a population with an Ne of about 100, and a small model
trained for them. With that model an estimate takes seconds:

``` r
library(NeuralNe)

file <- system.file("extdata", "simulated.gen", package = "NeuralNe")
model <- system.file("extdata", "model", package = "NeuralNe")
result <- estimate_ne(file, model = model)
result
#> Effective population size (Ne): posterior median and credible interval
#> 
#>        dataset estimate lower_95 upper_95
#>  simulated.gen      103     71.4      164
```

`plot(result)` draws the posterior, and `summary(result)` says more about the data and the model.

For your own data, leave out `model`. A model that suits the data is then trained, and kept for the
next time. Each population in the file gets an estimate, and by default up to an hour of training,
after some time to simulate. `max_time` sets that limit, in seconds:

<!-- not run -->

``` r
result <- estimate_ne("my-data.gen", max_time = 600)
```

If the samples are of one population over time, say when each was taken, in generations. They then
give one estimate together:

<!-- not run -->

``` r
result <- estimate_ne("my-samples.gen", generations = c(0, 4))
```

`check = TRUE` also compares your data with the simulations, to show whether the model's
assumptions suit them. `?estimate_ne` describes every setting.

## Citation

There is no paper to cite yet. Until there is, `citation("NeuralNe")` gives a reference to the
package.

## Contributing

Bug reports and questions are welcome as
[issues](https://github.com/andrewthomasjones/NeuralNe/issues). To change something yourself, see
the [contributing guide](https://github.com/andrewthomasjones/NeuralNe/blob/main/CONTRIBUTING.md).
Everyone taking part is asked to follow the
[code of conduct](https://github.com/andrewthomasjones/NeuralNe/blob/main/CODE_OF_CONDUCT.md).

## License

GPL (\>= 3); see [LICENSE.md](https://github.com/andrewthomasjones/NeuralNe/blob/main/LICENSE.md).

# NeuralNe 0.0.0.9000

* Several of these need version 0.1.0a3 of the Python package `neuralne`, which `install_neuralne()`
  now installs; among them are the progress and message changes ("no available trained models"),
  the check names, the posterior reporting, linkage maps used in full, datasets that can't be
  simulated, the clearer genepop checks and file format, stopping a run when told to, and two
  sessions training the same model. With 0.1.0a2 the R package works as before for those.
* `simulate_pop()` no longer writes a genepop file: `write_genepop()` saves the samples. It shows a
  spinner with the time spent while it runs, and no progress with `verbose = FALSE`. The Python package
  gets a `progress` argument for the same.
* The progress shows the training step every few steps and names which datasets are simulated: those
  that test the model (validation, calibration) or those it learns from. The loss is labelled "current
  loss" and "lowest loss so far" and shown only when a model is trained: `train_ne_model()` and
  `neuralne train`, not `estimate_ne()` or `neuralne estimate`.
* When no trained model can be used, the message says "no available trained models", and names the
  closest cached model only when there is one that nearly fits.
* `check_data()` names a single sample's statistics without a number (`he`, not `he[1]`).
* `plot()` draws Ne on a linear scale and without the numbers beside the curves.
* `estimate_ne()` no longer cuts the posterior off at the limits of the prior: the estimate,
  intervals and half-percent posterior come from the whole mixture and may fall outside the prior.
  `below_prior` and `above_prior` are still the shares outside it. The warning that part of the
  posterior lies outside the prior is given from 1 % (was 0.1 %), its class is now
  `NeuralNe_warning_posterior_outside_prior` (was `NeuralNe_warning_posterior_cut_at_prior`), and
  `print()` and `summary()` say "outside the prior" instead of "cut off".
* A new warning, `NeuralNe_warning_posterior_not_unimodal`, is given when the 95 % highest-density
  region of the posterior has more than one part (the posterior has more than one peak). It says
  how much of that region is in the smaller part and that more loci or individuals may give a
  single peak.
* `plot()` of estimates draws the whole posterior, not cut off at the prior, with an x axis that
  covers the posteriors, their intervals and the models' priors.
* `install_neuralne()` lists the packages it downloads and says the disk space taken once installed.
* The word "contemporary" is no longer used: the package, its output and its documentation say
  "effective population size (Ne)".
* `ne_cache_dir()` reports where trained models are cached.
* `install_neuralne()` installs the Python package that NeuralNe uses, with a Python of its own.
* `estimate_ne()` estimates effective population size from genepop files, with training options from `train_control()`.
* `train_ne_model()` trains the model that an estimate would use, `check_data()` compares the data with the simulations,
  `read_genepop()` reads a genepop file and `simulate_pop()` makes one to try.
* `ne_cache_models()`, `ne_cache_size()` and `ne_cache_clear()` show and clear what is kept.
* `summary()` and `plot()` show the result of `estimate_ne()`, which now also holds the whole posterior and the names of
  the files. `diagnostics()` shows how well its models were trained, and `plot()` of a model the course of its training.
* `write_genepop()` saves samples that were read or simulated, and perhaps changed, as a genepop file.
* `load_ne_model()` loads a trained model from its folder. A model, its plot and `diagnostics()` show which training step
  was kept.
* `estimate_ne()` and `train_ne_model()` say why no trained model could be used again, if there are any.
* `estimate_ne(check = TRUE)` also compares the data with the simulations, as `check_data()` does.
* `neuralne_sitrep()` shows which Python and which versions are used.
* R 4.2 or later is needed, as by the packages that NeuralNe uses.
* The package comes with example data, a small model trained for them and its result, which the examples use.
* If the Python package is too old for something, the error says how to update it. `neuralne_sitrep()` also says if it
  is older than NeuralNe is made for.
* A genepop file that another program damaged on export, by losing homozygous genotypes, is refused or gets a warning.
* A genotype with one of its two alleles missing (such as `0200`) is read as missing. The file was refused before.
* The disk space of an install that `install_neuralne()` replaced is freed when NeuralNe is next used, once it has not been
  in use for a day. A run of more than a day keeps its install.
* Microsatellite data in which no locus varies get an error that says so.
* Files from `write_genepop()`, and the example file, can be read by graph4lg, which took each genotype for that of the
  next locus. They now hold `name, 0101`, not `name , 0101`. Names of individuals that contain a space still confuse it.
* `linkage` in `estimate_ne()`, `train_ne_model()` and `check_data()` takes a linkage map and uses it in full: each
  locus's chromosome and, if the file has them, positions in cM. Before, the file only gave the number of chromosomes;
  for that, give the number. It is an error if a locus of the data is not in the map or not placed on a chromosome
  (none given, `NA` or 0), or if a position is above 1000 cM, as base pairs would be. The warning
  `NeuralNe_warning_loci_not_in_map` is gone.
* Datasets that can't be simulated, as too few of their loci vary, are left out of `check_data()`, which used to stop,
  and of training, with the warning `NeuralNe_warning_simulations_skipped`. It happens with linked loci (a linkage
  map, or with a high `maf` also a number of chromosomes) when `prior` allows a very small Ne.
* Two sessions that train the same model at the same time no longer damage it.
* A training run stops when told to (for example by an interrupt), instead of going on or hanging
  while it cleans up.
* `help("NeuralNe_conditions")` lists the classes of the warnings and errors.

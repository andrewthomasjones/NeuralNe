test_that("genotypes are arrays by individual, locus and copy, with NA where missing", {
  local_stand_in()
  found <- read_genepop("a.gen")
  expect_s3_class(found, "ne_samples")
  expect_named(found, c("genotypes", "individuals", "loci", "markers", "generations", "path"))
  first <- found$genotypes[[1L]]
  expect_identical(dim(first), c(2L, 3L, 2L))
  expect_identical(first["i1", , ], rbind(x = 1L:2L, y = 3L:4L, z = NA_integer_))
  expect_identical(first["i2", "y", ], 7L:8L)
  expect_identical(found$genotypes[[2L]]["i3", , 2L], c(x = 12L, y = 14L, z = 16L))
  file <- file.path("~", "a.gen")
  expect_identical(request_of(read_genepop(file, "snps")), list(path = path.expand(file), markers = "snps"))
  expect_error(read_genepop(c("a", "b")), "one file", class = "NeuralNe_error_invalid_input")
})

test_that("samples are written as they were read, with 0 where missing", {
  local_stand_in()
  samples <- read_genepop("a.gen")
  expect_invisible(write_genepop(samples, "new.gen"))
  sent <- request_of(write_genepop(samples, file.path("~", "new.gen")))
  expect_identical(sent$path, path.expand(file.path("~", "new.gen")))
  expect_identical(sent$genotypes, list(
    list(list(list(1L, 2L), list(3L, 4L), list(0L, 0L)), list(list(5L, 6L), list(7L, 8L), list(9L, 10L))),
    list(list(list(11L, 12L), list(13L, 14L), list(15L, 16L)))
  ))
  expect_identical(sent$individuals, list(list("i1", "i2"), list("i3")))
  expect_identical(sent$loci, list("x", "y", "z"))
  expect_identical(sent$markers, "microsatellites")
})

test_that("a single sample, individual and locus are written as lists too", {
  local_stand_in()
  samples <- read_genepop("a.gen")
  samples$genotypes <- list(samples$genotypes[[1L]][2L, 3L, , drop = FALSE])
  samples$individuals <- list("i2")
  samples$loci <- "z"
  sent <- request_of(write_genepop(samples, "new.gen"))
  expect_identical(sent$genotypes, list(list(list(list(9L, 10L)))))
  expect_identical(sent$individuals, list(list("i2")))
  expect_identical(sent$loci, list("z"))
})

test_that("what holds no genotypes that can be written is refused", {
  local_stand_in()
  refused <- function(x, words) {
    return(expect_error(write_genepop(x, "new.gen"), words, class = "NeuralNe_error_invalid_input"))
  }
  refused(list(), "read_genepop")
  empty <- new_ne_samples(list(individuals = list(list("i")), loci = list("x"), markers = "snps"))
  refused(empty, "must have genotypes")
  samples <- read_genepop("a.gen")
  expect_error(write_genepop(samples, ""), "path", class = "NeuralNe_error_invalid_input")
  samples$genotypes[[1L]] <- samples$genotypes[[1L]][1L, , ]
  refused(samples, "drop = FALSE")
  samples$genotypes[[1L]] <- array("1", c(2L, 3L, 2L))
  refused(samples, "numbers")
  samples$genotypes[[1L]] <- array(1L, c(2L, 3L, 1L))
  error <- refused(samples, "copy")
  expect_identical(as.character(error$call[[1L]]), "write_genepop")
})

test_that("genotypes whose names are out of step with the samples' are refused", {
  local_stand_in()
  samples <- read_genepop("a.gen")
  refused <- function(x, words = "in the same order") {
    error <- expect_error(write_genepop(x, "new.gen"), words, class = "NeuralNe_error_invalid_input")
    expect_identical(as.character(error$call[[1L]]), "write_genepop")
    return(invisible(NULL))
  }
  change <- function(what, value) {
    samples[[what]] <- value
    return(samples)
  }
  reordered <- change("genotypes", lapply(samples$genotypes, function(each) each[, 3L:1L, , drop = FALSE]))
  refused(reordered)
  refused(change("individuals", list(c("i2", "i1"), "i3")))
  refused(change("loci", c("x", "y", "other")))
  fewer <- change("genotypes", lapply(samples$genotypes, function(each) each[, -1L, , drop = FALSE]))
  fewer$loci <- c("x", "y")
  refused(fewer)
  refused(change("individuals", list(c("i1", NA), "i3")), "NA")
  refused(change("loci", c("x", NA, "z")), "NA")
  refused(change("individuals", samples$individuals[1L]), "as many samples")

  # Changed in both, or without names in the arrays.
  reordered$loci <- rev(samples$loci)
  expect_identical(request_of(write_genepop(reordered, "new.gen"))$loci, list("z", "y", "x"))
  unnamed <- change("genotypes", lapply(samples$genotypes, unname))
  expect_identical(
    request_of(write_genepop(unnamed, "new.gen")), request_of(write_genepop(samples, "new.gen"))
  )
})

test_that("an older Python's ne key still gives target_ne", {
  older <- new_ne_samples(list(ne = 100L, realized_ne = 91.744, markers = "snps"))
  expect_identical(c(older$target_ne, older$realized_ne), c(100.0, 91.744))
})

test_that("a simulation gives the size asked for and the realized one", {
  local_stand_in()
  made <- simulate_pop(100L, c(2L, 1L), 3L, generations = c(0L, 4L))
  expect_null(made$genotypes)
  expect_null(made$path)
  expect_identical(made$generations, c(0L, 4L))
  expect_identical(c(made$target_ne, made$realized_ne), c(100.0, 91.744))
  sent <- request_of(simulate_pop(100L, c(2L, 1L), 3L, generations = c(0L, 4L), missing_rate = 0.1))
  expect_setequal(names(sent), setdiff(names(formals(simulate_pop)), "verbose"))
  expect_identical(
    sent[c("ne", "sample_size", "missing_rate")], list(ne = 100L, sample_size = list(2L, 1L), missing_rate = 0.1)
  )
  expect_error(simulate_pop(100L, 5L, 3L, verbose = "yes"), "verbose", class = "NeuralNe_error_invalid_input")
})

test_that("simulating a population shows a spinner unless verbose is FALSE", {
  local_stand_in()
  drawn <- new.env()
  local_mocked_bindings(
    cli_progress_bar = function(...) "bar",
    cli_progress_update = function(id, extra, ...) assign(id, c(drawn[[id]], extra$text), envir = drawn),
    cli_progress_done = function(...) NULL,
    is_dynamic_tty = function() TRUE,
    .package = "cli"
  )
  simulate_pop(100L, 5L, 3L)
  expect_match(drawn$bar[1L], "^simulating samples, ")
  rm("bar", envir = drawn)
  simulate_pop(100L, 5L, 3L, verbose = FALSE)
  expect_null(drawn$bar)
})

test_that("samples print as a few lines, without the genotypes", {
  local_stand_in()
  expect_snapshot({
    read_genepop("a.gen")
    simulate_pop(100L, c(2L, 1L), 3L)
  })
})

test_that("the real Python package writes what it reads", {
  skip_without_neuralne()
  file <- withr::local_tempfile(fileext = ".gen")
  settings <- list(
    ne = 100L, sample_size = c(4L, 3L), n_loci = 5L, generations = c(0L, 2L), missing_rate = 0.3, seed = 3L
  )
  simulated <- do.call(simulate_pop, settings)
  expect_identical(simulated$target_ne, 100.0)
  expect_true(anyNA(simulated$genotypes[[1L]]))
  expect_identical(basename(write_genepop(simulated, file)), basename(file))
  expect_identical(lapply(read_genepop(file)$genotypes, unname), lapply(simulated$genotypes, unname))
})

test_that("the real Python package writes samples that were changed", {
  skip_without_neuralne()
  samples <- simulate_pop(100L, c(4L, 3L), 5L, generations = c(0L, 2L), missing_rate = 0.3, seed = 3L)
  samples$genotypes[[2L]] <- samples$genotypes[[2L]][2L, , , drop = FALSE]
  samples$individuals[[2L]] <- samples$individuals[[2L]][2L]
  file <- withr::local_tempfile(fileext = ".gen")
  expect_identical(basename(write_genepop(samples, file)), basename(file))
  found <- read_genepop(file)
  expect_identical(found[c("genotypes", "individuals", "loci", "markers")], samples[names(found)[1L:4L]])
})

test_that("a simulation without its size, sample or loci is refused", {
  local_mocked_bindings(call_python = function(...) stop("started", call. = FALSE))
  expect_error(simulate_pop(100L), "`sample_size` and `n_loci` must be given", class = "NeuralNe_error_invalid_input")
  expect_error(simulate_pop(sample_size = 9L, n_loci = 5L), "`ne` must", class = "NeuralNe_error_invalid_input")
})

test_that("a large size is written out", {
  large <- new_ne_samples(list(target_ne = 100000L, realized_ne = 99999.96, markers = "snps"))
  expect_output(print(large), "Ne 100,000, realized as 100,000")
})

test_that("one of anything is written in the singular", {
  single <- function(markers) new_ne_samples(list(individuals = list(list("i")), loci = list("x"), markers = markers))
  expect_output(print(single("snps")), "^1 SNP in 1 sample of 1 individual$")
  expect_output(print(single("microsatellites")), "^1 microsatellite in 1 sample of 1 individual$")
})

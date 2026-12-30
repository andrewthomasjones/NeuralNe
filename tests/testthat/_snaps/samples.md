# samples print as a few lines, without the genotypes

    Code
      read_genepop("a.gen")
    Output
      3 microsatellites in 2 samples of 2, 1 individuals
      File: /data/a.gen
    Code
      simulate_pop(100L, c(2L, 1L), 3L)
    Output
      3 SNPs in 2 samples of 2, 1 individuals
      Generations: 0, 4
      Simulated: Ne 100, realized as 91.7
      File: /data/new.gen


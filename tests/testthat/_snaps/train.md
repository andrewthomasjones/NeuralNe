# the models that Python trained are returned, with what was asked for

    Code
      models <- train_ne_model(c("a.gen", "b.gen"), cache_dir = "caches", seed = 7L)
    Message
      i 1 of 2 models was already trained.

# a model prints as a few lines

    Code
      print(model)
    Output
      A model trained to estimate Ne
        markers:      500 SNPs
        sample sizes: 30, 25
        generations:  0, 4
        prior:        10 to 100,000
        training:     146 steps, ended by max_time
        folder:       m1


# a log shows each stage, a model used again, and advice on the sampling plan

    Code
      invisible(estimate_ne(c("a.gen", "b.gen"), generations = c(0L, 4L)))
    Message
      i `sampling` is "unknown". If you know how the samples were taken, "I" or "II" is better: see `?NeuralNe::estimate_ne()`.
      i 2 estimates, each with a model of its own, and up to 1 h to fit it.
      v c.gen, population 2: fitted an NPE model in 1 min 5 s (300 steps).
      i a.gen, b.gen: used a model already fitted.

# training options print one to a line

    Code
      print(train_control(augment = c("flip", "permute")))
    Output
      network:       default
      learning_rate: 0.001
      lr_cuts:       3
      lr_factor:     0.5
      patience:      5
      eval_every:    100
      max_steps:     none
      grad_clip:     1
      batch_size:    64
      n_validation:  1024
      n_calibration: 1024
      augment:       flip, permute
      device:        cpu
      resume:        TRUE


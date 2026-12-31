# Stands in for `python -m neuralne run request result --stop-with-parent`, so that the link can be
# tested where there is no Python. The function requested says what to do.
arguments <- commandArgs(trailingOnly = TRUE)
stopifnot(identical(arguments[c(1L, 4L)], c("run", "--stop-with-parent")))
request <- jsonlite::fromJSON(arguments[2L], simplifyVector = FALSE)
send <- function(answer) {
  answer <- utils::modifyList(list(format = 1L, version = "9.9.9"), answer)
  json <- jsonlite::toJSON(answer, auto_unbox = TRUE, null = "null", digits = NA)
  return(writeLines(enc2utf8(json), arguments[3L], useBytes = TRUE))
}
say <- function(...) {
  return(cat(..., "\n", sep = ""))
}
given <- request$arguments
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))

switch(
  request$`function`,
  echo = {
    # The text of the request, as numbers and nulls must be right there and not only once parsed.
    text <- paste(readLines(arguments[2L], encoding = "UTF-8", warn = FALSE), collapse = "\n")
    send(list(ok = TRUE, value = list(request = text, threads = Sys.getenv("OMP_NUM_THREADS", "unset"))))
  },
  progress = {
    say("not ours")
    say("@neuralne {\"event\":\"progress\",\"stage\":\"training\",\"done\":1}")
    say("@neuralne {\"event\":\"warning\",\"code\":\"loci_dropped\",\"message\":\"sent again with the result\"}")
    cat("@neuralne {\"event\":\"progress\",\"stage\":\"training\",\"done\":2}\n")
    send(list(ok = TRUE, value = 1L))
  },
  warn = send(list(ok = TRUE, value = "done", warnings = list(
    list(code = "loci_dropped", label = "simulated", population = 0L, message = "3 loci {dropped}"),
    list(code = "small_sample", label = NULL, population = NULL, message = "few individuals")
  ))),
  fail = {
    send(list(ok = FALSE, error = list(code = given$code, type = "ValueError", message = "a {bad} value")))
    quit(status = 1L)
  },
  estimate_ne = {
    say("@neuralne {\"event\":\"progress\",\"label\":\"simulated.gen, population 2\",\"stage\":\"trained\",",
        "\"done\":300,\"elapsed\":65,\"number\":1,\"count\":2}")
    # The request goes in the first model's folder, for the test to read.
    value <- jsonlite::fromJSON(file.path(dirname(script), "estimates.json"), simplifyVector = FALSE)
    value[[1L]]$model$directory <- paste(readLines(arguments[2L]), collapse = "")
    send(list(ok = TRUE, value = value))
  },
  train_ne_model = {
    value <- jsonlite::fromJSON(file.path(dirname(script), "estimates.json"), simplifyVector = FALSE)
    value <- lapply(value, function(each) each$model)
    value[[1L]]$directory <- paste(readLines(arguments[2L]), collapse = "")
    send(list(ok = TRUE, value = value))
  },
  unknown = {
    # A Python package of another version, which doesn't know what it is asked for.
    send(list(version = given$version, ok = FALSE, error = list(code = given$code, message = given$message)))
    quit(status = 1L)
  },
  old = send(list(format = 0L, ok = TRUE, value = 1L)),
  new = send(list(format = 2L, ok = TRUE, value = 1L)),
  no_package = {
    message("/usr/bin/python: No module named neuralne")
    quit(status = 1L)
  },
  die = {
    say("@neuralne {\"event\":\"warning\",\"code\":\"loci_dropped\",\"message\":\"3 loci dropped\"}")
    message("Killed {here}")
    quit(status = 9L)
  },
  wait = {
    # A child, as Python has workers, which must end with it.
    child <- processx::process$new(file.path(R.home("bin"), "Rscript"), c("-e", "Sys.sleep(60L)"))
    writeLines(as.character(child$get_pid()), paste0(given$pid_file, "-child"))
    writeLines(as.character(Sys.getpid()), given$pid_file)
    Sys.sleep(60L)
  },
  {
    # A recorded answer. The request goes where the test asks, for it to read.
    copy <- Sys.getenv("STAND_IN_REQUEST")
    if (nzchar(copy)) file.copy(arguments[2L], copy, overwrite = TRUE)
    answers <- jsonlite::fromJSON(file.path(dirname(script), "answers.json"), simplifyVector = FALSE)
    send(list(ok = TRUE, value = answers[[request$`function`]]))
  }
)

# Running a function of the Python package in a process of its own. `python/src/neuralne/remote.py`
# is the other side, and describes the messages.

message_format <- 1L
event_prefix <- "@neuralne "

# Seconds a run gets to stop by itself, saving its place, before it is ended.
stop_wait <- 10L

# Call a Python function and return its result, a list as parsed from JSON.
#
# arguments: a named list; NULL is Python's None. A list argument of length one needs I().
# on_progress: called with each progress event, a list with `label`, `stage`, `done` and so on.
# on_wait: called several times a second, whether or not there is news.
call_python <- function(
  name, arguments = list(), on_progress = NULL, on_wait = NULL, call = rlang::caller_env()
) {
  python <- require_python(call)
  folder <- tempfile("neuralne-")
  dir.create(folder)
  files <- file.path(folder, c(request = "request.json", result = "result.json", log = "log.txt"))
  names(files) <- c("request", "result", "log")
  write_request(name, arguments, files[["request"]])
  install <- if (is_ours(python)) current_install()
  process <- start_python(python, files, call)
  on.exit(stop_python(process), add = TRUE)
  given <- listen(process, on_progress, while_in_use(install, on_wait))

  if (!file.exists(files[["result"]])) {
    # The result repeats every warning, but there is none.
    for (warning in given) {
      warn_from_python(warning, call)
    }
    abort_no_result(python, process$get_exit_status(), files[["log"]], call)
  }
  answer <- jsonlite::fromJSON(files[["result"]], simplifyVector = FALSE)
  check_format(answer, call)
  for (warning in answer$warnings) {
    warn_from_python(warning, call)
  }
  if (!isTRUE(answer$ok)) {
    check_version(answer, call)
    abort_from_python(answer$error, files[["log"]], call)
  }
  unlink(folder, recursive = TRUE)
  return(answer$value)
}

write_request <- function(name, arguments, path) {
  request <- list(
    format = message_format, caller = paste("NeuralNe", utils::packageVersion("NeuralNe")),
    `function` = name, arguments = if (length(arguments)) arguments else stats::setNames(list(), character())
  )
  # Infinity and NaN are written as strings, which Python expects, and other numbers in the 17 digits
  # that give back the same number.
  json <- jsonlite::toJSON(request, auto_unbox = TRUE, null = "null", na = "string", digits = I(17L))
  connection <- file(path, "wb") # as bytes, or Windows would write in its own encoding
  on.exit(close(connection))
  writeLines(enc2utf8(json), connection, useBytes = TRUE)
  return(invisible(NULL))
}

# The program and arguments that run a request. Tests put a stand-in here.
python_command <- function(python, ours) {
  # -I: ignore the user's Python settings, which are for other Pythons than ours. In one of their own,
  # those settings may be how it finds neuralne (PYTHONPATH, or `pip install --user`).
  return(c(python, if (ours) "-I", "-X", "utf8", "-u", "-m", "neuralne"))
}

# Is this the Python of the install in use, rather than one of the user's?
is_ours <- function(python) {
  folder <- current_install()
  return(!is.null(folder) && identical(python, python_in(folder)))
}

# Run Python for a short answer, without a request: its status, stdout and stderr.
run_python <- function(python, arguments, ours = is_ours(python)) {
  return(tryCatch(
    processx::run(
      python, c(if (ours) "-I", "-X", "utf8", arguments), error_on_status = FALSE, env = python_environment(ours)
    ),
    error = function(problem) list(status = 1L, stdout = "", stderr = conditionMessage(problem))
  ))
}

last_line <- function(text) {
  return(utils::tail(strsplit(trimws(text), "\r?\n")[[1L]], 1L))
}

# Does what `neuralne --version` printed name the message format of this package?
speaks_our_format <- function(printed) {
  theirs <- sub("^.*message format ([0-9]+).*$", "\\1", trimws(printed))
  return(identical(theirs, as.character(message_format)))
}

# The environment variables for Python. R adds folders to where libraries are looked for, and a
# session may limit threads, for R's sake: neither is meant for Python. Our own Python needs no such
# folders at all, but one of the user's may, as on a cluster, so that only loses those inside R.
python_environment <- function(ours = TRUE, inherited = Sys.getenv(), r_home = R.home()) {
  kept <- stats::setNames(as.character(inherited), names(inherited))
  if (!ours) {
    # Never load a file of the working directory, such as random.py, in place of a package. -I does
    # this for ours. The option -P would too, but stops a Python older than 3.11 with an obscure error.
    kept["PYTHONSAFEPATH"] <- "1"
  }
  if (!"TORCHINDUCTOR_CACHE_DIR" %in% names(kept)) {
    # PyTorch would make a folder beside R's own temporary one, and leave it there.
    kept["TORCHINDUCTOR_CACHE_DIR"] <- file.path(tempdir(), "torchinductor")
  }
  for (name in intersect(c("LD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH"), names(kept))) {
    folders <- strsplit(kept[[name]], ":", fixed = TRUE)[[1L]]
    folders <- folders[!ours & nzchar(folders) & !startsWith(folders, r_home)]
    kept[name] <- paste(folders, collapse = ":")
  }
  emptied <- names(kept) %in% c("LD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH") & !nzchar(kept)
  return(kept[!emptied & !grepl("^(OMP|MKL|KMP|OPENBLAS)_", names(kept))])
}

start_python <- function(python, files, call = rlang::caller_env()) {
  ours <- is_ours(python)
  if (ours) {
    folder <- current_install()
    mark_used(folder)
    remove_old_installs(dirname(folder))
  }
  command <- python_command(python, ours)
  process <- tryCatch(
    processx::process$new(
      command[1L], c(command[-1L], "run", files[["request"]], files[["result"]], "--stop-with-parent"),
      stdin = "|", stdout = "|", stderr = files[["log"]], encoding = "UTF-8", cleanup_tree = TRUE,
      env = python_environment(ours)
    ),
    error = function(problem) {
      said <- as_lines(conditionMessage(problem))
      return(abort_neuralne("no_python", c("{.path {python}} can't be run.", said), call))
    }
  )
  return(process)
}

# Read what Python says until it ends. Returns the warnings it gave.
listen <- function(process, on_progress, on_wait = NULL) {
  given <- list()
  ended <- FALSE
  while (!ended) {
    # Looked at first: what was written just before the end is then still read.
    alive <- process$is_alive()
    process$poll_io(200L)
    said <- process$read_output_lines()
    for (line in said[startsWith(said, event_prefix)]) {
      event <- jsonlite::fromJSON(substring(line, nchar(event_prefix) + 1L), simplifyVector = FALSE)
      if (identical(event$event, "progress") && !is.null(on_progress)) {
        on_progress(event)
      } else if (identical(event$event, "warning")) {
        given <- c(given, list(event))
      }
    }
    if (!is.null(on_wait)) {
      on_wait()
    }
    # Not until the output closes: if the system ended Python, its workers would hold that open.
    ended <- !alive && length(said) == 0L
  }
  return(given)
}

# Make sure that a run is over: it is still going if the user interrupted R, and if the system ended
# Python then its workers may be.
stop_python <- function(process) {
  on.exit(process$kill_tree()) # also if the user interrupts the wait
  # On Windows Python never gets the interrupt; its checkpoints survive being ended.
  if (process$is_alive() && !on_windows()) {
    process$interrupt()
    process$wait(stop_wait * 1000L)
  }
  return(invisible(NULL))
}

# How to update the Python package: install_neuralne() changes nothing for users who name their own Python.
update_hint <- function() {
  if (is.null(getOption("NeuralNe.python"))) {
    return("Run {.run NeuralNe::install_neuralne()} to update it.")
  }
  return("Update it in the Python that you named, with {.code pip install --upgrade neuralne}.")
}

check_format <- function(answer, call) {
  if (identical(as.numeric(answer$format), as.numeric(message_format))) {
    return(invisible(NULL))
  }
  if (isTRUE(answer$format > message_format)) {
    remedy <- "Update the R package NeuralNe."
  } else {
    remedy <- update_hint()
  }
  versions <- "NeuralNe {utils::packageVersion('NeuralNe')} and the Python package {.pkg neuralne} {answer$version}"
  return(abort_neuralne("version_mismatch", c(paste(versions, "can't work together."), i = remedy), call))
}

# An error because the Python package is too old to have a function or an argument, or too new.
check_version <- function(answer, call) {
  unknown <- "^no function '|unexpected keyword argument '[^']*' [(]from |^missing a required argument"
  if (!identical(answer$error$code, "invalid_input") || !grepl(unknown, answer$error$message)) {
    return(invisible(NULL))
  }
  if (is_older(answer$version, python_release)) {
    problem <- "too old"
    remedy <- update_hint()
  } else if (is_older(python_release, answer$version)) {
    problem <- "too new"
    remedy <- "Update the R package NeuralNe."
  } else {
    return(invisible(NULL))
  }
  return(abort_neuralne("version_mismatch", c(
    paste0(
      "{.pkg neuralne} {answer$version} is ", problem,
      " for this: this version of NeuralNe is made for {python_release}."
    ),
    x = as_text(answer$error$message), i = remedy
  ), call))
}

# Whether one version of the Python package comes before another. Not known of a version with more to it,
# such as 0.1.0.dev1, which only a developer has.
is_older <- function(version, than) {
  versions <- lapply(c(version, than), as_version)
  return(!any(vapply(versions, is.null, logical(1L))) && versions[[1L]] < versions[[2L]])
}

# A Python version in the numbers that R compares: 0.1.0a2 comes before 0.1.0b1, 0.1.0rc1 and 0.1.0.
as_version <- function(text) {
  parts <- regmatches(text, regexec("^([0-9]+(?:\\.[0-9]+)*)(?:(a|b|rc)([0-9]+))?$", text, perl = TRUE))[[1L]]
  if (length(parts) == 0L) {
    return(NULL)
  }
  stage <- if (nzchar(parts[3L])) c(match(parts[3L], c("a", "b", "rc")), parts[4L]) else c("4", "0")
  return(numeric_version(paste(c(parts[2L], stage), collapse = ".")))
}

warn_from_python <- function(warning, call) {
  # R prints the call before the warning and cuts a long one off, which looks like a cut-off message.
  call <- if (is.environment(call)) rlang::frame_call(call) else call
  call <- if (rlang::is_call_simple(call)) call[1L]
  label <- if (length(warning$label) && nzchar(warning$label)) paste0(warning$label, ": ")
  cli::cli_warn(
    as_text(paste0(label, warning$message)),
    class = c(paste0("NeuralNe_warning_", warning$code), "NeuralNe_warning"), call = call,
    code = warning$code, label = warning$label, population = warning$population
  )
  return(invisible(NULL))
}

abort_from_python <- function(error, log, call) {
  hint <- if (identical(error$code, "internal")) {
    c(i = "This is probably a mistake in NeuralNe. Details are in {.path {log}}, until R is closed.")
  }
  return(abort_neuralne(error$code, c(as_text(as_r_words(error$message)), hint), call))
}

# Python's words for values as R has them. Only after a word that brings in a value, and not where they
# begin a file's name, as the message may hold the user's own words too.
as_r_words <- function(message) {
  words <- c(None = "NULL", True = "TRUE", False = "FALSE", inf = "Inf", "-inf" = "-Inf", nan = "NaN")
  for (word in names(words)) {
    alone <- paste0("(?<= or | to | be | got | and )", word, "(?=[ ,;:)]|\\.?$|\\. )")
    message <- gsub(alone, words[[word]], message, perl = TRUE)
  }
  return(message)
}

# Python ended without an answer: it lacks the package, could not start, or was ended by the system.
abort_no_result <- function(python, status, log, call) {
  said <- if (file.exists(log)) readLines(log, warn = FALSE, encoding = "UTF-8") else character()
  if (any(grepl("No module named '?neuralne", said))) {
    abort_neuralne("no_python", c(
      "The Python at {.path {python}} does not have the package {.pkg neuralne}.",
      i = "Install it there with pip, or let {.run NeuralNe::install_neuralne()} make a Python for NeuralNe.",
      " " = "Your own Python is used for as long as {.code options(NeuralNe.python = )} names it."
    ), call)
  }
  return(abort_neuralne("stopped", c(
    "Python stopped without an answer (exit status {status}).",
    as_lines(utils::tail(said[nzchar(said)], 1L)),
    i = "The computer may have too little memory. Details are in {.path {log}}, until R is closed."
  ), call))
}

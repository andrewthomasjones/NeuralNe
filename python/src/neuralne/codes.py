"""What programs that call this package go by: the message format, and warning and error codes."""

# The number of the format of requests and results (`remote.py`). It goes up only when a change
# would break the caller.
MESSAGE_FORMAT = 1

# What a `NeWarning` can be about. A code stays the same when the wording of its message changes.
WARNING_CODES = {
    "all_biallelic": "said to be microsatellites, but no locus has more than two alleles",
    "alleles_lumped": "a locus has more alleles than the model was fitted for",
    "cache_damaged": "a saved model, simulations or unfinished fitting could not be read",
    "cache_unwritable": "the cache could not be written to, or cleared",
    "fewer_alleles": "a locus has fewer alleles than the model was fitted for",
    "few_homozygotes": "far fewer SNP genotypes are homozygous than random mating would give",
    "individuals_dropped": "individuals were left out for missing genotypes",
    "loci_dropped": "loci were left out: no variation, or a rare allele below the filter",
    "marker_tag_ignored": "the file's tag and `markers` disagree about what the loci are",
    "missing_rate_outside_model": "more or fewer genotypes are missing than the model expects",
    "missing_rate_rounded": "so few genotypes are missing that the model ignores it",
    "no_change_statistic": "the data check has no statistic for change between samples",
    "posterior_not_unimodal": "the posterior has more than one peak",
    "posterior_outside_prior": "part of the posterior lies outside the prior's limits",
    "simulations_skipped": "some datasets could not be simulated, and were left out",
    "slow_simulation": "fitting an NPE model had to wait for simulations",
    "training_cut_short": "fitting an NPE model reached a limit before its loss levelled off",
    "training_resumed": "an interrupted fitting run was continued",
}

# What can go wrong in a request from another program (`neuralne run`).
ERROR_CODES = {
    "file_error": "a file could not be read or written",
    "file_not_found": "a file does not exist",
    "internal": "anything else, most likely a mistake in this package",
    "interrupted": "the run was stopped",
    "invalid_input": "the data or a setting can't be used",
    "out_of_memory": "there was not enough memory",
    "simulation_failed": "no data like these could be simulated",
    "version_mismatch": "the caller and this package use different message formats",
    "worker_stopped": "a process that simulates data stopped, perhaps for lack of memory",
}

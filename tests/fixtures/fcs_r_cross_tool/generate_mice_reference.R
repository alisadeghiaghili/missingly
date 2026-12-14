# generate_mice_reference.R — planned R `mice` counterpart for the FCS
# cross-tool fixture (issue #71).
#
# STATUS: NOT YET EXECUTED. R is not installed on the development machine;
# this script is scaffolding awaiting a CI job or a manual run on an R
# machine. It must not be treated as evidence of anything until it has run
# and its artifact has been reviewed (see README.md).
#
# Pinned provenance (mirrors tests/fixtures/mice_numeric_fcs):
#   R           4.4.2
#   mice        3.19.0  (CRAN)
#   nnet        recommended package, provides polr for method = "polr"
#   seed        71
#   m           3 chains, maxit = 10
#
# Usage (from this directory, with R + mice installed):
#   Rscript generate_mice_reference.R
#
# Emits `fcs_reference_r.json` with the same metric schema as
# generate_fcs_reference.py:
#   chain_<i>_mean_<col>            per-chain mean of imputed cells (numeric)
#   chain_<i>_prop_<col>_<level>    per-chain proportion of imputed cells
#   rubin_qbar_slope_y_x1           Rubin q-bar of lm(y ~ x1) across chains
#   rubin_df_slope_y_x1             Rubin (large-sample) degrees of freedom
#   rubin_fmi_slope_y_x1            Rubin small-sample fraction of missing
#                                   information
#
# The Rubin quantities are computed manually from the per-imputation lm
# fits, mirroring exactly the equations in missingly/mi.py
# (pool_scalar_estimates; Rubin 1987 eqs. 3.1-3.6), so both sides of the
# comparison pool identically. The dataset SHA-256 is deliberately absent:
# the validator recomputes it from the CSV itself (same convention as
# tests/fixtures/mice_numeric_fcs/validate_cross_tool_comparison.py).

suppressPackageStartupMessages({
  library(mice)
})

SEED <- 71L
M <- 3L
MAXIT <- 10L

set.seed(SEED)

dat <- read.csv("fcs_cross_tool.csv", stringsAsFactors = TRUE)
dat$b <- factor(dat$b)
dat$m <- factor(dat$m)
dat$o <- factor(dat$o, ordered = TRUE, levels = c("low", "mid", "high"))

method <- c(
  x1 = "",
  x2 = "",
  y  = "",
  b  = "logreg",
  m  = "polyreg",
  o  = "polr"
)

imp <- mice(
  dat,
  m = M,
  maxit = MAXIT,
  method = method,
  seed = SEED,
  printFlag = FALSE
)

# Missingness mask from the original (incomplete) data.
missing_mask <- lapply(dat, function(col) is.na(col))

metrics <- list()

# --- per-chain and pooled means of the imputed cells of y -------------------
chain_means <- numeric(M)
for (i in seq_len(M)) {
  completed <- complete(imp, i)
  chain_means[i] <- mean(completed$y[missing_mask$y])
  metrics[[paste0("chain_", i, "_mean_y")]] <- chain_means[i]
}
metrics[["pooled_mean_y"]] <- mean(chain_means)

# --- per-chain and pooled proportions of imputed categorical cells ---------
for (column in c("b", "m", "o")) {
  levels_column <- levels(dat[[column]])
  per_chain <- matrix(NA_real_, nrow = M, ncol = length(levels_column),
                      dimnames = list(NULL, levels_column))
  for (i in seq_len(M)) {
    completed <- complete(imp, i)
    imputed <- completed[[column]][missing_mask[[column]]]
    for (j in seq_along(levels_column)) {
      per_chain[i, j] <- mean(imputed == levels_column[j])
    }
  }
  for (j in seq_along(levels_column)) {
    level <- levels_column[j]
    for (i in seq_len(M)) {
      metrics[[paste0("chain_", i, "_prop_", column, "_", level)]] <-
        per_chain[i, j]
    }
    metrics[[paste0("pooled_prop_", column, "_", level)]] <-
      mean(per_chain[, j])
  }
}

# --- Rubin-pooled slope of lm(y ~ x1), manual mirroring of mi.py -----------
estimates <- numeric(M)
variances <- numeric(M)
for (i in seq_len(M)) {
  fit <- summary(lm(y ~ x1, data = complete(imp, i)))$coefficients["x1", ]
  estimates[i] <- fit["Estimate"]
  variances[i] <- fit["Std. Error"]^2
}
q_bar <- mean(estimates)
u_bar <- mean(variances)
b_var <- stats::var(estimates)
total_var <- u_bar + (1 + 1 / M) * b_var
r_inv <- (1 + 1 / M) * b_var / u_bar
nu <- (M - 1) * (1 + u_bar / ((1 + 1 / M) * b_var))^2
fmi_small <- (r_inv + 2 / (nu + 3)) / (r_inv + 1)

metrics[["rubin_qbar_slope_y_x1"]] <- q_bar
metrics[["rubin_df_slope_y_x1"]] <- nu
metrics[["rubin_fmi_slope_y_x1"]] <- fmi_small

# --- hand-rolled JSON (keeps the script dependency-free beyond mice) -------
stopifnot(all(vapply(metrics, function(v) is.finite(v), logical(1))))

json_lines <- c(
  "{",
  '  "reference_tool": "R mice",',
  sprintf('  "reference_tool_version": "%s",',
          as.character(utils::packageVersion("mice"))),
  sprintf('  "seed": %d,', SEED),
  '  "metrics": {',
  paste0(
    sprintf('    "%s": %.15g', names(metrics), as.numeric(metrics)),
    collapse = ",\n"
  ),
  "  }",
  "}"
)

writeLines(json_lines, "fcs_reference_r.json")
cat("wrote fcs_reference_r.json with", length(metrics), "metrics\n")
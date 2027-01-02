#!/usr/bin/env Rscript
# Project Optimus Oncology Dose-Optimization Audit — release Independent R 4.5.3 + fixest 0.14.2 + survival Cross-Verification Engine
# 1) fixest::feols Two-Way FE DiD + fixest::feglm Two-Way FE Logistic DiD (quarter-clustered, HC1, Driscoll-Kraay lag-2/4 HAC, half-year block)
#    across explicit_dose_opt, explicit_dose_opt_no_tm (excl. 'Project Optimus'), explicit_dose_opt_strict_neutral (excl. 'Project Optimus' & 'RP2D'),
#    strict_rdo, pure_matched_backbone_rdo (no kw short-circuit + antineoplastic-only), and broad_opt
# 2) Dynamic Yearly Event Studies (ref = 2020 primary; ref = 2019 & ref = 2021 sensitivities) + Joint Pre-Trend Wald Tests
# 3) Policy-cutpoint (Jan 2023 draft, Aug 2024 final), incomplete-2026Q4 / excl-2026, Confirmed-Ex-US (excl. Unspecified),
#    US x Industry 3-way interaction (overall & location-confirmed), and Overlap-Weighted (ATO) / Entropy-Balanced TWFE DiD sensitivities
# 4) Quarterly Aggregate Newey-West HAC ITS serial-correlation check
# 5) Horvitz-Thompson (N_h / n_h) Population-Weighted PPV & Sensitivity verification (400-trial oncology strict RDO + 200-trial explicit opt + 200-trial non-oncology controls)
# 6) Layer B Three-State Accounting (146/146 official FDA labels; ZERO structural-zero imputation!), 5,000-resample drug bootstrap 95% CIs,
#    Kaplan-Meier right-censored 24m/36m cumulative incidence (postapproval RDO & EMA authorization), BLENREP 2020 vs 2025 sensitivity, and Marketed-only sensitivity

suppressPackageStartupMessages({
  library(jsonlite)
  library(fixest)
  library(sandwich)
  library(lmtest)
  library(quantreg)
  library(survival)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) >= 1 && nzchar(args[1])) {
  base_dir <- args[1]
} else {
  all_args <- commandArgs(trailingOnly = FALSE)
  sp <- sub("^--file=", "", all_args[grep("^--file=", all_args)])
  sp <- gsub("~\\+~", " ", sp)
  base_dir <- normalizePath(file.path(dirname(sp), "..", ".."))
}
res_dir <- file.path(base_dir, "_WORK", "03_results")
ver_dir <- file.path(base_dir, "_WORK", "06_verification")

si <- capture.output(sessionInfo())
writeLines(si, file.path(res_dir, "r_session_info.txt"))
writeLines(si, file.path(ver_dir, "r_session_info.txt"))

df_q   <- read.csv(file.path(res_dir, "p14_quarterly_its.csv"), stringsAsFactors = FALSE)
df_did <- read.csv(file.path(res_dir, "p14_layerA_did_trials.csv"), stringsAsFactors = FALSE)
df_val <- read.csv(file.path(res_dir, "p14_validation_400_audit.csv"), stringsAsFactors = FALSE)
df_nme <- read.csv(file.path(res_dir, "p14_layerB_nme_tolerability.csv"), stringsAsFactors = FALSE)

# 1. Quarterly Aggregate Newey-West HAC ITS (serial-correlation robustness check)
run_its <- function(col) {
  f <- as.formula(paste(col, "~ q_idx + post_optimus + t_after"))
  m <- lm(f, data = df_q)
  ct <- coeftest(m, vcov = NeweyWest(m, lag = 2, prewhite = FALSE, adjust = FALSE))
  list(
    baseline_slope_pp = round(ct["q_idx", 1], 4),
    baseline_p        = round(ct["q_idx", 4], 6),
    level_shift_pp    = round(ct["post_optimus", 1], 4),
    level_se          = round(ct["post_optimus", 2], 4),
    level_p           = round(ct["post_optimus", 4], 6),
    slope_change_pp   = round(ct["t_after", 1], 4),
    slope_se          = round(ct["t_after", 2], 4),
    slope_p           = round(ct["t_after", 4], 6)
  )
}
its_exp <- run_its("onc_exp_opt_pct")
its_brd <- run_its("onc_broad_pct")
its_rdo <- run_its("onc_rdo_pct")
its_3p3 <- run_its("onc_trad_3p3_pct")

# 2. Primary fixest::feols TWFE DiD & fixest::feglm TWFE Logistic DiD
df_did$did_int       <- df_did$is_oncology * df_did$post_optimus
df_did$did_int_draft <- df_did$is_oncology * df_did$post_draft
df_did$did_int_final <- df_did$is_oncology * df_did$post_final
df_did$half_year     <- paste0(df_did$start_year, "_H", ifelse(as.integer(substr(df_did$start_quarter, 6, 6)) <= 2, 1, 2))

run_feols_did <- function(col, dat = df_did, int_col = "did_int", w = NULL) {
  f <- as.formula(paste(col, "~", int_col, "+ is_strict_ph1 + is_industry + us_site | is_oncology + start_quarter"))
  if (is.null(w)) {
    m_cl  <- feols(f, data = dat, vcov = ~start_quarter)
    m_hc1 <- feols(f, data = dat, vcov = "HC1")
    m_dk2 <- feols(f, data = dat, panel.id = ~is_oncology + q_idx, vcov = DK(lag = 2))
    m_dk4 <- feols(f, data = dat, panel.id = ~is_oncology + q_idx, vcov = DK(lag = 4))
    m_hy  <- feols(f, data = dat, vcov = ~half_year)
  } else {
    m_cl  <- feols(f, data = dat, weights = w, vcov = ~start_quarter)
    m_hc1 <- feols(f, data = dat, weights = w, vcov = "HC1")
    m_dk2 <- feols(f, data = dat, weights = w, panel.id = ~is_oncology + q_idx, vcov = DK(lag = 2))
    m_dk4 <- feols(f, data = dat, weights = w, panel.id = ~is_oncology + q_idx, vcov = DK(lag = 4))
    m_hy  <- feols(f, data = dat, weights = w, vcov = ~half_year)
  }
  ct_cl  <- coeftable(m_cl)
  ct_hc1 <- coeftable(m_hc1)
  ct_dk2 <- coeftable(m_dk2)
  ct_dk4 <- coeftable(m_dk4)
  ct_hy  <- coeftable(m_hy)
  ci_cl  <- as.numeric(confint(m_cl)[int_col, ]) * 100
  ci_dk2 <- as.numeric(confint(m_dk2)[int_col, ]) * 100
  ci_dk4 <- as.numeric(confint(m_dk4)[int_col, ]) * 100
  ci_hy  <- as.numeric(confint(m_hy)[int_col, ]) * 100
  b <- as.numeric(ct_cl[int_col, 1]) * 100
  se_cl <- as.numeric(ct_cl[int_col, 2]) * 100
  p_cl  <- as.numeric(ct_cl[int_col, 4])
  se_hc <- as.numeric(ct_hc1[int_col, 2]) * 100
  p_hc  <- as.numeric(ct_hc1[int_col, 4])
  df_cl <- as.integer(degrees_freedom(m_cl, type = "t"))

  # TWFE Logistic OR via fixest::feglm (absorbing is_oncology + start_quarter FE, quarter-clustered SE!)
  feglm_or <- NA; feglm_ci <- c(NA, NA); feglm_p <- NA
  if (is.null(w)) {
    tryCatch({
      mg <- suppressMessages(feglm(f, data = dat, family = binomial(), vcov = ~start_quarter))
      cg <- coeftable(mg)
      if (int_col %in% rownames(cg)) {
        bl <- as.numeric(cg[int_col, 1])
        sl <- as.numeric(cg[int_col, 2])
        feglm_or <- round(exp(bl), 4)
        feglm_ci <- c(round(exp(bl - 1.96 * sl), 3), round(exp(bl + 1.96 * sl), 3))
        feglm_p  <- round(as.numeric(cg[int_col, 4]), 6)
      }
    }, error = function(e) {})
  }

  list(
    n = nrow(dat),
    feols_did_pp = round(b, 4),
    feols_se_cluster_qtr_pp = round(se_cl, 4),
    feols_df_cluster_qtr = df_cl,
    feols_ci95_cluster_qtr = c(round(ci_cl[1], 3), round(ci_cl[2], 3)),
    feols_p_cluster_qtr = round(p_cl, 6),
    feols_se_hc1_pp = round(se_hc, 4),
    feols_p_hc1 = round(p_hc, 6),
    dk_lag2_se_pp = round(as.numeric(ct_dk2[int_col, 2]) * 100, 4),
    dk_lag2_ci95 = c(round(ci_dk2[1], 3), round(ci_dk2[2], 3)),
    dk_lag2_p = round(as.numeric(ct_dk2[int_col, 4]), 6),
    dk_lag4_se_pp = round(as.numeric(ct_dk4[int_col, 2]) * 100, 4),
    dk_lag4_ci95 = c(round(ci_dk4[1], 3), round(ci_dk4[2], 3)),
    dk_lag4_p = round(as.numeric(ct_dk4[int_col, 4]), 6),
    halfyear_cluster_se_pp = round(as.numeric(ct_hy[int_col, 2]) * 100, 4),
    halfyear_cluster_ci95 = c(round(ci_hy[1], 3), round(ci_hy[2], 3)),
    halfyear_cluster_p = round(as.numeric(ct_hy[int_col, 4]), 6),
    twfe_feglm_or = feglm_or,
    twfe_feglm_ci95 = feglm_ci,
    twfe_feglm_p = feglm_p
  )
}

fe_exp         <- run_feols_did("explicit_dose_opt")
fe_exp_notm    <- run_feols_did("explicit_dose_opt_no_tm")
fe_exp_neutral <- run_feols_did("explicit_dose_opt_strict_neutral")
fe_rdo         <- run_feols_did("strict_rdo")
fe_pure_rdo    <- run_feols_did("pure_matched_backbone_rdo")
fe_brd         <- run_feols_did("broad_opt")

# Econometric Sensitivities:
# (a) Incomplete 2026Q4 & Excl. 2026
df_no_q4   <- df_did[df_did$start_quarter != "2026Q4", ]
df_no_2026 <- df_did[df_did$start_year <= 2025, ]
fe_exp_no26q4 <- run_feols_did("explicit_dose_opt", df_no_q4)
fe_rdo_no26q4 <- run_feols_did("strict_rdo", df_no_q4)
fe_exp_no2026 <- run_feols_did("explicit_dose_opt", df_no_2026)
fe_rdo_no2026 <- run_feols_did("strict_rdo", df_no_2026)

# (b) Policy cutpoints: Jan 2023 Draft Guidance & Aug 2024 Final Guidance
fe_exp_draft <- run_feols_did("explicit_dose_opt", df_did, int_col = "did_int_draft")
fe_rdo_draft <- run_feols_did("strict_rdo", df_did, int_col = "did_int_draft")
fe_exp_final <- run_feols_did("explicit_dose_opt", df_did, int_col = "did_int_final")
fe_rdo_final <- run_feols_did("strict_rdo", df_did, int_col = "did_int_final")

# (c) Confirmed Ex-US spillover (stripping Unspecified region_group!)
df_conf_loc <- df_did[df_did$region_group != "Unspecified", ]
df_conf_exus <- df_conf_loc[df_conf_loc$us_site == 0, ]
fe_exp_conf_exus <- run_feols_did("explicit_dose_opt", df_conf_exus)

# (d) Overlap Weighting (ATO, Li-Morgan-Zaslavsky) balancing phase, sponsor, US site, and start_year between Oncology and Controls
ps_mod <- glm(is_oncology ~ factor(phase_group) + is_industry + us_site + factor(start_year), data = df_did, family = binomial())
ps_hat <- pmin(0.999, pmax(0.001, predict(ps_mod, type = "response")))
df_did$ato_w <- ifelse(df_did$is_oncology == 1, 1 - ps_hat, ps_hat)
fe_exp_ato <- run_feols_did("explicit_dose_opt", df_did, w = df_did$ato_w)
fe_rdo_ato <- run_feols_did("strict_rdo", df_did, w = df_did$ato_w)

# (e) Entropy Balancing (reweighting Non-Oncology controls to EXACTLY match Oncology covariate means on Phase I, Phase I/II, Industry, US site, Post-2022)
X_eb <- cbind(
  as.numeric(df_did$phase_group == "Phase I"),
  as.numeric(df_did$phase_group == "Phase I/II"),
  df_did$is_industry,
  df_did$us_site,
  df_did$post_optimus
)
trt_idx <- df_did$is_oncology == 1
ctl_idx <- df_did$is_oncology == 0
target_m <- colMeans(X_eb[trt_idx, , drop = FALSE])
X_ctl <- X_eb[ctl_idx, , drop = FALSE]
eb_obj <- function(lam) {
  eta <- as.vector(X_ctl %*% lam)
  eta <- eta - max(eta)
  w <- exp(eta)
  log(sum(w)) - sum(lam * target_m)
}
eb_grad <- function(lam) {
  eta <- as.vector(X_ctl %*% lam)
  eta <- eta - max(eta)
  w <- exp(eta)
  w <- w / sum(w)
  as.vector(crossprod(X_ctl, w)) - target_m
}
opt_eb <- optim(rep(0, ncol(X_eb)), eb_obj, eb_grad, method = "BFGS", control = list(reltol = 1e-12, maxit = 500))
w_ctl_raw <- exp(as.vector(X_ctl %*% opt_eb$par) - max(as.vector(X_ctl %*% opt_eb$par)))
w_ctl_eb  <- w_ctl_raw / sum(w_ctl_raw) * sum(trt_idx)
df_did$eb_w <- 1.0
df_did$eb_w[ctl_idx] <- w_ctl_eb
eb_max_smd <- max(abs(colSums(X_ctl * (w_ctl_eb / sum(w_ctl_eb))) - target_m))
fe_exp_eb <- run_feols_did("explicit_dose_opt", df_did, w = df_did$eb_w)
fe_rdo_eb <- run_feols_did("strict_rdo", df_did, w = df_did$eb_w)

# Baseline LPM + Logit HC3 for parity
run_did_pair <- function(col, dat, include_ph1 = TRUE) {
  covs <- if (include_ph1) "is_oncology + post_optimus + did_int + is_strict_ph1 + is_industry + us_site" else "is_oncology + post_optimus + did_int + is_industry + us_site"
  f <- as.formula(paste(col, "~", covs))
  m_lpm <- lm(f, data = dat)
  ct_lpm <- coeftest(m_lpm, vcov = vcovHC(m_lpm, type = "HC3"))
  m_log <- glm(f, data = dat, family = binomial())
  ct_log <- coeftest(m_log, vcov = vcovHC(m_log, type = "HC3"))
  bl <- ct_log["did_int", 1]; sel <- ct_log["did_int", 2]
  list(
    lpm_pp      = round(ct_lpm["did_int", 1] * 100, 4),
    lpm_se_pp   = round(ct_lpm["did_int", 2] * 100, 4),
    lpm_ci_low  = round((ct_lpm["did_int", 1] - 1.96 * ct_lpm["did_int", 2]) * 100, 3),
    lpm_ci_high = round((ct_lpm["did_int", 1] + 1.96 * ct_lpm["did_int", 2]) * 100, 3),
    lpm_p       = round(ct_lpm["did_int", 4], 6),
    logit_or      = round(exp(bl), 4),
    logit_ci_low  = round(exp(bl - 1.96 * sel), 3),
    logit_ci_high = round(exp(bl + 1.96 * sel), 3),
    logit_p       = round(ct_log["did_int", 4], 6)
  )
}
d_exp <- run_did_pair("explicit_dose_opt", df_did, TRUE)
d_brd <- run_did_pair("broad_opt", df_did, TRUE)
d_rdo <- run_did_pair("strict_rdo", df_did, TRUE)

# 2b. fixest::feols Dynamic Yearly Event Study (ref = 2020 primary + ref = 2019 & ref = 2021 sensitivities!)
run_feols_es <- function(col, ref_yr = 2020) {
  f <- as.formula(paste0(col, " ~ i(start_year, is_oncology, ref = ", ref_yr, ") + is_strict_ph1 + is_industry + us_site | is_oncology + start_year"))
  m_cl  <- feols(f, data = df_did, vcov = ~start_quarter)
  m_hc1 <- feols(f, data = df_did, vcov = "HC1")
  ct_cl <- coeftable(m_cl)
  ci_mat <- confint(m_cl) * 100
  ev_table <- list()
  for (yy in setdiff(2015:2026, ref_yr)) {
    nm <- paste0("start_year::", yy, ":is_oncology")
    if (nm %in% rownames(ct_cl)) {
      est <- as.numeric(ct_cl[nm, 1]) * 100
      pv  <- as.numeric(ct_cl[nm, 4])
      ev_table[[as.character(yy)]] <- list(
        year = yy, did_pp = round(est, 3),
        ci_low = round(as.numeric(ci_mat[nm, 1]), 3), ci_high = round(as.numeric(ci_mat[nm, 2]), 3), p = round(pv, 5)
      )
    }
  }
  pre_yrs <- setdiff(2015:2021, ref_yr)
  pre_pat_21 <- paste0("start_year::(", paste(pre_yrs, collapse = "|"), "):is_oncology")
  pre_yrs_19 <- setdiff(2015:2019, ref_yr)
  pre_pat_19 <- paste0("start_year::(", paste(pre_yrs_19, collapse = "|"), "):is_oncology")
  w_cl_19  <- wald(m_cl, keep = pre_pat_19, print = FALSE)
  w_cl_21  <- wald(m_cl, keep = pre_pat_21, print = FALSE)
  w_hc1_21 <- wald(m_hc1, keep = pre_pat_21, print = FALSE)
  list(
    ref_year = ref_yr,
    pre_2015_2019_wald_f_qtr = round(as.numeric(w_cl_19$stat), 3),
    pre_2015_2019_wald_p_qtr = round(as.numeric(w_cl_19$p), 4),
    pre_2015_2021_wald_f_qtr = round(as.numeric(w_cl_21$stat), 3),
    pre_2015_2021_wald_p_qtr = round(as.numeric(w_cl_21$p), 4),
    pre_2015_2021_wald_f_hc1 = round(as.numeric(w_hc1_21$stat), 3),
    pre_2015_2021_wald_p_hc1 = round(as.numeric(w_hc1_21$p), 4),
    yearly_estimates = ev_table
  )
}
es_exp      <- run_feols_es("explicit_dose_opt", 2020)
es_exp_19   <- run_feols_es("explicit_dose_opt", 2019)
es_exp_21   <- run_feols_es("explicit_dose_opt", 2021)
es_rdo      <- run_feols_es("strict_rdo", 2020)
es_rdo_19   <- run_feols_es("strict_rdo", 2019)
es_rdo_21   <- run_feols_es("strict_rdo", 2021)
es_brd      <- run_feols_es("broad_opt", 2020)

# 3. Horvitz-Thompson (N_h / n_h) Population-Weighted Validation Verification (NCT-disjoint eval)
tp_w <- sum(df_val$ht_weight[df_val$classifier_rdo == 1 & df_val$source_evidenced_rdo == 1])
fp_w <- sum(df_val$ht_weight[df_val$classifier_rdo == 1 & df_val$source_evidenced_rdo == 0])
fn_w <- sum(df_val$ht_weight[df_val$classifier_rdo == 0 & df_val$source_evidenced_rdo == 1])
tn_w <- sum(df_val$ht_weight[df_val$classifier_rdo == 0 & df_val$source_evidenced_rdo == 0])
ht_ppv  <- round(100 * tp_w / (tp_w + fp_w), 4)
ht_sens <- round(100 * tp_w / (tp_w + fn_w), 4)
ht_spec <- round(100 * tn_w / (tn_w + fp_w), 4)

# 3b. Oncology US x Industry x Post 3-way interaction (overall AND location-confirmed excluding Unspecified!)
df_onc <- df_did[df_did$is_oncology == 1, ]
m_us_ind <- feols(explicit_dose_opt ~ post_optimus * is_industry * us_site + is_strict_ph1, data = df_onc, vcov = ~start_quarter)
ct_us_ind <- coeftable(m_us_ind)
ci_us_ind <- as.numeric(confint(m_us_ind)["post_optimus:is_industry:us_site", ]) * 100

df_onc_conf <- df_onc[df_onc$region_group != "Unspecified", ]
m_us_ind_conf <- feols(explicit_dose_opt ~ post_optimus * is_industry * us_site + is_strict_ph1, data = df_onc_conf, vcov = ~start_quarter)
ct_us_ind_c <- coeftable(m_us_ind_conf)
ci_us_ind_c <- as.numeric(confint(m_us_ind_conf)["post_optimus:is_industry:us_site", ]) * 100

# 4. Layer A Quantile Regressions (Overall & Actual-Only Sensitivity for Enrollment & Duration)
df_enr <- df_onc[!is.na(df_onc$enrollment) & df_onc$enrollment <= 2000, ]
rq_enr <- rq(enrollment ~ strict_rdo + is_strict_ph1 + is_industry + us_site + post_optimus, tau = 0.5, data = df_enr)
s_enr  <- summary(rq_enr, se = "nid")$coefficients
df_enr_act <- df_enr[df_enr$enrollment_type == "ACTUAL", ]
rq_enr_act <- rq(enrollment ~ strict_rdo + is_strict_ph1 + is_industry + us_site + post_optimus, tau = 0.5, data = df_enr_act)
s_enr_act  <- summary(rq_enr_act, se = "nid")$coefficients

df_dur <- df_onc[!is.na(df_onc$duration_months), ]
rq_dur <- rq(duration_months ~ strict_rdo + is_strict_ph1 + is_industry + us_site + post_optimus, tau = 0.5, data = df_dur)
s_dur  <- summary(rq_dur, se = "nid")$coefficients
df_dur_act <- df_dur[df_dur$primary_comp_type == "ACTUAL", ]
rq_dur_act <- rq(duration_months ~ strict_rdo + is_strict_ph1 + is_industry + us_site + post_optimus, tau = 0.5, data = df_dur_act)
s_dur_act  <- summary(rq_dur_act, se = "nid")$coefficients

# 5. Layer B Three-State Accounting (STRICTLY reported standalone DR%; ZERO structural-zero imputation!)
df_dr <- df_nme[!is.na(df_nme$dose_reduction_pct), ]
stopifnot(all(df_dr$dose_reduction_pct > 0))
df_dr_mkt <- df_dr[df_dr$is_us_withdrawn_or_discontinued == 0, ]

set.seed(20261225)
boot_med <- function(x, B = 5000) {
  x <- x[!is.na(x)]
  if (length(x) < 2) return(c(NA, NA))
  ms <- replicate(B, median(sample(x, length(x), replace = TRUE)))
  round(as.numeric(quantile(ms, c(0.025, 0.975))), 2)
}
overall_dr_med <- round(median(df_dr$dose_reduction_pct), 4)
overall_dr_ci  <- boot_med(df_dr$dose_reduction_pct)
mkt_dr_med     <- round(median(df_dr_mkt$dose_reduction_pct), 4)
mkt_dr_ci      <- boot_med(df_dr_mkt$dose_reduction_pct)

sm_sub <- df_nme[df_nme$modality == "Oral Small Molecule", ]
oral_sm_med_dr <- round(median(sm_sub$dose_reduction_pct, na.rm = TRUE), 4)
oral_sm_med_di <- round(median(sm_sub$dose_interruption_pct, na.rm = TRUE), 4)
all_nme_med_dc <- round(median(df_nme$discontinuation_pct, na.rm = TRUE), 4)

# Kaplan-Meier censoring-adjusted 24-month & 36-month cumulative incidence for Postapproval RDO & EMA Authorization
km_at <- function(time_mo, event, horizon_mo) {
  sf <- survfit(Surv(pmax(0.001, time_mo), event) ~ 1)
  sm <- summary(sf, times = horizon_mo, extend = TRUE)
  ci_pct <- round((1 - sm$surv) * 100, 2)
  lo_pct <- round((1 - sm$upper) * 100, 2)
  hi_pct <- round((1 - sm$lower) * 100, 2)
  list(cum_inc_pct = ci_pct, ci95 = c(lo_pct, hi_pct))
}
km_rdo_24 <- km_at(df_nme$km_post_rdo_time_mo, df_nme$post_approval_dose_opt, 24)
km_rdo_36 <- km_at(df_nme$km_post_rdo_time_mo, df_nme$post_approval_dose_opt, 36)
km_ema_24 <- km_at(df_nme$km_ema_time_mo, df_nme$ema_authorised, 24)
km_ema_36 <- km_at(df_nme$km_ema_time_mo, df_nme$ema_authorised, 36)

# EMA lag Hodges-Lehmann & BLENREP sensitivity (excluding BLENREP reapproval lag / re-anchoring to 2020)
ema_lags_active <- df_nme$ema_lag_months[df_nme$ema_authorised == 1 & !is.na(df_nme$ema_lag_months)]
wt_ema_act <- wilcox.test(ema_lags_active, mu = 0, conf.int = TRUE)
ema_lags_no_blenrep <- df_nme$ema_lag_months[df_nme$ema_authorised == 1 & df_nme$application_number != "BLA761440" & !is.na(df_nme$ema_lag_months)]
ema_lags_ever <- df_nme$ema_lag_months[df_nme$ema_ever_authorised == 1 & !is.na(df_nme$ema_lag_months)]
wt_ema_ever <- wilcox.test(ema_lags_ever, mu = 0, conf.int = TRUE)

out <- list(
  r_version = R.version.string,
  fixest_version = as.character(packageVersion("fixest")),
  its_oncology_explicit_opt = its_exp,
  its_oncology_broad = its_brd,
  its_oncology_strict_rdo = its_rdo,
  its_oncology_trad_3p3 = its_3p3,
  fixest_feols_did = list(
    explicit_dose_opt = fe_exp,
    explicit_dose_opt_no_tm = fe_exp_notm,
    explicit_dose_opt_strict_neutral = fe_exp_neutral,
    strict_rdo = fe_rdo,
    pure_matched_backbone_rdo = fe_pure_rdo,
    broad_opt = fe_brd
  ),
  econometric_sensitivities = list(
    excl_2026Q4_explicit_opt = fe_exp_no26q4,
    excl_2026Q4_strict_rdo = fe_rdo_no26q4,
    excl_2026_explicit_opt = fe_exp_no2026,
    excl_2026_strict_rdo = fe_rdo_no2026,
    cutpoint_jan2023_draft_explicit_opt = fe_exp_draft,
    cutpoint_jan2023_draft_strict_rdo = fe_rdo_draft,
    cutpoint_aug2024_final_explicit_opt = fe_exp_final,
    cutpoint_aug2024_final_strict_rdo = fe_rdo_final,
    confirmed_ex_us_explicit_opt = fe_exp_conf_exus,
    overlap_weighted_ato_explicit_opt = fe_exp_ato,
    overlap_weighted_ato_strict_rdo = fe_rdo_ato,
    entropy_balanced_explicit_opt = fe_exp_eb,
    entropy_balanced_strict_rdo = fe_rdo_eb,
    entropy_balance_max_abs_mean_diff = round(eb_max_smd, 8)
  ),
  did_models = list(
    explicit_opt_lpm_pp = d_exp$lpm_pp, explicit_opt_lpm_se_pp = d_exp$lpm_se_pp,
    explicit_opt_lpm_ci_low = d_exp$lpm_ci_low, explicit_opt_lpm_ci_high = d_exp$lpm_ci_high, explicit_opt_lpm_p = d_exp$lpm_p,
    explicit_opt_logit_or = d_exp$logit_or, explicit_opt_logit_ci_low = d_exp$logit_ci_low, explicit_opt_logit_ci_high = d_exp$logit_ci_high, explicit_opt_logit_p = d_exp$logit_p,
    broad_opt_lpm_pp = d_brd$lpm_pp, broad_opt_lpm_ci_low = d_brd$lpm_ci_low, broad_opt_lpm_ci_high = d_brd$lpm_ci_high, broad_opt_lpm_p = d_brd$lpm_p,
    strict_rdo_lpm_pp = d_rdo$lpm_pp, strict_rdo_lpm_ci_low = d_rdo$lpm_ci_low, strict_rdo_lpm_ci_high = d_rdo$lpm_ci_high, strict_rdo_lpm_p = d_rdo$lpm_p,
    strict_rdo_logit_or = d_rdo$logit_or, strict_rdo_logit_ci_low = d_rdo$logit_ci_low, strict_rdo_logit_ci_high = d_rdo$logit_ci_high, strict_rdo_logit_p = d_rdo$logit_p
  ),
  parallel_trends_event_study = es_exp,
  parallel_trends_event_study_ref2019 = es_exp_19,
  parallel_trends_event_study_ref2021 = es_exp_21,
  parallel_trends_broad_opt = es_brd,
  parallel_trends_strict_rdo = es_rdo,
  parallel_trends_strict_rdo_ref2019 = es_rdo_19,
  parallel_trends_strict_rdo_ref2021 = es_rdo_21,
  validation_400 = list(
    n = nrow(df_val),
    ht_ppv_pct = ht_ppv,
    ht_sensitivity_pct = ht_sens,
    ht_specificity_pct = ht_spec
  ),
  us_x_industry_interaction = list(
    three_way_pp = round(as.numeric(ct_us_ind["post_optimus:is_industry:us_site", 1]) * 100, 4),
    three_way_se_pp = round(as.numeric(ct_us_ind["post_optimus:is_industry:us_site", 2]) * 100, 4),
    three_way_ci95 = c(round(ci_us_ind[1], 3), round(ci_us_ind[2], 3)),
    three_way_p = round(as.numeric(ct_us_ind["post_optimus:is_industry:us_site", 4]), 6),
    confirmed_location_n = nrow(df_onc_conf),
    confirmed_three_way_pp = round(as.numeric(ct_us_ind_c["post_optimus:is_industry:us_site", 1]) * 100, 4),
    confirmed_three_way_se_pp = round(as.numeric(ct_us_ind_c["post_optimus:is_industry:us_site", 2]) * 100, 4),
    confirmed_three_way_ci95 = c(round(ci_us_ind_c[1], 3), round(ci_us_ind_c[2], 3)),
    confirmed_three_way_p = round(as.numeric(ct_us_ind_c["post_optimus:is_industry:us_site", 4]), 6)
  ),
  quantile_models = list(
    enrollment_rdo_delta = round(s_enr["strict_rdo", 1], 4),
    enrollment_rdo_se = round(s_enr["strict_rdo", 2], 4),
    enrollment_rdo_ci_low = round(s_enr["strict_rdo", 1] - 1.96 * s_enr["strict_rdo", 2], 2),
    enrollment_rdo_ci_high = round(s_enr["strict_rdo", 1] + 1.96 * s_enr["strict_rdo", 2], 2),
    enrollment_rdo_p = round(s_enr["strict_rdo", 4], 6),
    enrollment_actual_n = nrow(df_enr_act),
    enrollment_actual_rdo_delta = round(s_enr_act["strict_rdo", 1], 4),
    enrollment_actual_rdo_se = round(s_enr_act["strict_rdo", 2], 4),
    enrollment_actual_rdo_ci_low = round(s_enr_act["strict_rdo", 1] - 1.96 * s_enr_act["strict_rdo", 2], 2),
    enrollment_actual_rdo_ci_high = round(s_enr_act["strict_rdo", 1] + 1.96 * s_enr_act["strict_rdo", 2], 2),
    enrollment_actual_rdo_p = round(s_enr_act["strict_rdo", 4], 6),
    duration_rdo_delta_mo = round(s_dur["strict_rdo", 1], 4),
    duration_rdo_se = round(s_dur["strict_rdo", 2], 4),
    duration_rdo_ci_low = round(s_dur["strict_rdo", 1] - 1.96 * s_dur["strict_rdo", 2], 2),
    duration_rdo_ci_high = round(s_dur["strict_rdo", 1] + 1.96 * s_dur["strict_rdo", 2], 2),
    duration_rdo_p = round(s_dur["strict_rdo", 4], 6),
    duration_actual_n = nrow(df_dur_act),
    duration_actual_rdo_delta_mo = round(s_dur_act["strict_rdo", 1], 4),
    duration_actual_rdo_se = round(s_dur_act["strict_rdo", 2], 4),
    duration_actual_rdo_ci_low = round(s_dur_act["strict_rdo", 1] - 1.96 * s_dur_act["strict_rdo", 2], 2),
    duration_actual_rdo_ci_high = round(s_dur_act["strict_rdo", 1] + 1.96 * s_dur_act["strict_rdo", 2], 2),
    duration_actual_rdo_p = round(s_dur_act["strict_rdo", 4], 6)
  ),
  layerB_summary = list(
    n_reported_dr = nrow(df_dr),
    overall_reported_median_dr_pct = overall_dr_med,
    overall_reported_boot_ci95 = overall_dr_ci,
    marketed_only_n_reported_dr = nrow(df_dr_mkt),
    marketed_only_median_dr_pct = mkt_dr_med,
    marketed_only_boot_ci95 = mkt_dr_ci,
    oral_sm_median_dr_pct = oral_sm_med_dr,
    oral_sm_median_di_pct = oral_sm_med_di,
    all_nme_median_dc_pct  = all_nme_med_dc,
    km_post_rdo_24m = km_rdo_24,
    km_post_rdo_36m = km_rdo_36,
    km_ema_auth_24m = km_ema_24,
    km_ema_auth_36m = km_ema_36,
    ema_active_n = length(ema_lags_active),
    ema_hl_lag_mo = round(as.numeric(wt_ema_act$estimate), 2),
    ema_hl_ci_low = round(as.numeric(wt_ema_act$conf.int[1]), 2),
    ema_hl_ci_high = round(as.numeric(wt_ema_act$conf.int[2]), 2),
    ema_wilcox_p = round(as.numeric(wt_ema_act$p.value), 6),
    ema_excl_blenrep_med_lag_mo = round(median(ema_lags_no_blenrep), 2),
    ema_ever_n = length(ema_lags_ever),
    ema_ever_hl_lag_mo = round(as.numeric(wt_ema_ever$estimate), 2),
    ema_ever_hl_ci_low = round(as.numeric(wt_ema_ever$conf.int[1]), 2),
    ema_ever_hl_ci_high = round(as.numeric(wt_ema_ever$conf.int[2]), 2)
  )
)

write_json(out, file.path(res_dir, "r_p14_exact_stats.json"), auto_unbox = TRUE, pretty = TRUE)
cat(sprintf(
  "R 4.5.3 + fixest %s DONE | ExpOpt=%+.2f pp (OR=%.2f, qtrP=%.4f) | NoTM=%+.2f pp | StrictRDO=%+.2f pp (DK2 P=%.4f) | PureRDO=%+.2f pp | ATO=%+.2f | EB=%+.2f (maxSMD=%.2e) | LayerB n=%d Med=%.1f%% [%.1f-%.1f] | KM PostRDO 24m=%.1f%% 36m=%.1f%% | KM EMA 24m=%.1f%% 36m=%.1f%%\n",
  as.character(packageVersion("fixest")),
  fe_exp$feols_did_pp, fe_exp$twfe_feglm_or, fe_exp$feols_p_cluster_qtr,
  fe_exp_notm$feols_did_pp,
  fe_rdo$feols_did_pp, fe_rdo$dk_lag2_p,
  fe_pure_rdo$feols_did_pp,
  fe_exp_ato$feols_did_pp, fe_exp_eb$feols_did_pp, eb_max_smd,
  nrow(df_dr), overall_dr_med, overall_dr_ci[1], overall_dr_ci[2],
  km_rdo_24$cum_inc_pct, km_rdo_36$cum_inc_pct,
  km_ema_24$cum_inc_pct, km_ema_36$cum_inc_pct
))

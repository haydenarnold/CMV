# ------------------------------------------------------------
# Coefficient Plot for lm / glm (binomial 등) - Standardized
# ------------------------------------------------------------
# 필요 패키지
# install.packages(c("broom","dplyr","ggplot2","forcats"))
library(broom)
library(dplyr)
library(ggplot2)
library(forcats)

coef_plot <- function(mod,
                      data = NULL,
                      var_labels = NULL,          # c("raw_name" = "Label")
                      terms_keep = NULL,
                      terms_drop = NULL,
                      drop_intercept = TRUE,
                      standardize = c("auto","beta","xonly","none"),
                      conf_level = 0.95,
                      model_number = NULL,
                      force_prefix = NULL,        # "Comment" or "Post" (모호한 이름 앞에 붙임)
                      file_basename = NULL,
                      save_png = TRUE, save_pdf = TRUE,
                      png_dpi = 300) {
  
  # 0) 표준화 방식
  standardize <- match.arg(standardize)
  if (standardize == "auto") {
    standardize <- if (inherits(mod, "lm")) "beta" else if (inherits(mod, "glm")) "xonly" else "beta"
  }
  
  # 1) 계수/CI (Wald)
  td <- try(tidy(mod, conf.int = TRUE, conf.level = conf_level, conf.method = "wald"), silent = TRUE)
  if (inherits(td, "try-error")) {
    sm <- summary(mod)
    co <- coef(sm)[, "Estimate"]; se <- coef(sm)[, "Std. Error"]
    z  <- qnorm(1 - (1 - conf_level)/2)
    td <- data.frame(
      term = rownames(coef(sm)),
      estimate = co,
      std.error = se,
      conf.low = co - z*se,
      conf.high = co + z*se,
      stringsAsFactors = FALSE
    )
    if ("Pr(>|t|)" %in% colnames(coef(sm))) td$p.value <- coef(sm)[, "Pr(>|t|)"]
    else if ("Pr(>|z|)" %in% colnames(coef(sm))) td$p.value <- coef(sm)[, "Pr(>|z|)"]
    else td$p.value <- NA_real_
  }
  
  # 2) 절편 제거
  if (drop_intercept) td <- td %>% filter(term != "(Intercept)")
  
  # 3) year 통제 제거 (C(yearxxxx) 형태 제거)
  td <- td %>% filter(!grepl("^C\\(year", term))
  
  # ✅ 3.6) 특정 변수들 제외(정확히 매칭)
  if (!is.null(terms_drop)) {
    td <- td %>% filter(!term %in% terms_drop)
  }
  
  # 4) sdX / sdY
  mf <- try(model.frame(mod), silent = TRUE)
  mm <- try(model.matrix(mod), silent = TRUE)
  sdY <- NA_real_
  if (!inherits(mf, "try-error") && inherits(mod, "lm")) {
    yvec <- model.response(mf)
    sdY <- sd(yvec, na.rm = TRUE)
  }
  sdX <- rep(NA_real_, nrow(td)); names(sdX) <- td$term
  if (!inherits(mm, "try-error")) {
    for (nm in colnames(mm)) {
      if (nm == "(Intercept)") next
      if (nm %in% td$term) sdX[nm] <- sd(mm[, nm], na.rm = TRUE)
    }
  }
  td$sdX <- sdX; td$sdY <- sdY
  
  # 5) 표준화
  td <- td %>%
    mutate(
      estimate_std = case_when(
        standardize == "beta"  ~ estimate * (sdX / sdY),
        standardize == "xonly" ~ estimate * sdX,
        TRUE                   ~ estimate
      ),
      se_std = case_when(
        standardize == "beta"  ~ std.error * (sdX / sdY),
        standardize == "xonly" ~ std.error * sdX,
        TRUE                   ~ std.error
      ),
      ci_low_std  = estimate_std - qnorm(1 - (1 - conf_level)/2) * se_std,
      ci_high_std = estimate_std + qnorm(1 - (1 - conf_level)/2) * se_std
    )
  if (standardize %in% c("beta","xonly")) {
    td <- td %>% filter(is.finite(estimate_std))
  }
  
  # === 6) 변수명 표준화 (상호작용 자동 치환) ===

  # 단일 항목 매핑 함수
  map_one <- function(x) {
    # Politicality1 -> Politicality 라벨 허용
    if (x == "Politicality1" && !is.null(var_labels) && !is.na(var_labels["Politicality"])) {
      return(unname(var_labels["Politicality"]))
    }
    if (!is.null(var_labels) && !is.na(var_labels[x])) return(unname(var_labels[x]))
    x
  }
  # term을 ':'로 분해 → 각 조각 매핑 → ' × '로 결합
  td <- td %>%
    mutate(
      label = vapply(strsplit(term, ":", fixed = TRUE),
                     function(parts) paste(vapply(parts, map_one, character(1)), collapse = " × "),
                     character(1))
    )
  
  
  # 2) 비유의 변수 제거 (p<.05만)
  # td <- td %>% filter(!is.na(p.value) & p.value < 0.05)
  
  # 선택 변수만 남기기 (옵션)
  if (!is.null(terms_keep)) {
    td <- td %>% filter(term %in% terms_keep | label %in% terms_keep)
  }
  
  # 표시용 정보/정렬
  td <- td %>%
    mutate(
      stars = case_when(
        p.value < 0.001 ~ "***",
        p.value < 0.01  ~ "**",
        p.value < 0.05  ~ "*",
        TRUE            ~ ""
      ),
      label_star = paste0(label, stars),
      effect_grp = case_when(
        ci_low_std > 0  ~ "Positive Effect",
        ci_high_std < 0 ~ "Negative Effect",
        TRUE            ~ "No Clear Effect"
      )
    ) %>%
    arrange(estimate_std) %>%
    mutate(
      label_star_f = fct_inorder(label_star),
      # 막대 높이를 주기 위한 y의 numeric 인덱스
      y_i = as.numeric(label_star_f),
      ci_mid   = (ci_low_std + ci_high_std)/2,          # CI 중심
      ci_width = (ci_high_std - ci_low_std)             # CI 길이
    )
  
  
  # 7) 플롯
  colmap <- c("Positive Effect" = "royalblue",
              "Negative Effect" = "indianred",
              "No Clear Effect" = "lightsteelblue")
  bar_height <- 0.45   # 한 행 높이 대비 막대 두께 (0~1). 필요시 0.35~0.6로 조절
  ttl <- if (!is.null(model_number)) paste0("Model ", model_number, ": Coefficient Plot")
  else "Coefficient Plot"
  # bar_half_height <- 0.22   # 막대 두께(행 높이의 절반). 필요시 0.18~0.30 사이로 조절.
  p <- ggplot(td, aes(y = label_star_f)) +
    geom_vline(xintercept = 0, linetype = "dashed", color = "grey50") +
    # CI 구간 선 (errorbarh로 강조)
    geom_errorbarh(aes(xmin = ci_low_std, xmax = ci_high_std, color = effect_grp),
                   height = 0.15, size = 1.3) +   # height=세로 두께, size=선 굵기
    # 포인트를 원형으로 크게
    geom_point(aes(x = estimate_std, color = effect_grp), 
               shape = 10, fill='white', size = 1.3, stroke = 0.5) +
    scale_color_manual(values = colmap) +
    labs(
      title = ttl,
      x = if (standardize == "none") "Coefficient (raw)"
      else if (standardize == "beta") expression("Standardized Coefficient ("*beta*"*)")
      else "Standardized Coefficient (by sdX)",
      y = "Variables"
    ) +
    theme_bw(base_size = 16) +
    theme(
      plot.title   = element_text(hjust = 0.5, size = 25, face='bold'),
      axis.title.y = element_text(size = 17, margin = margin(r = 10)),
      axis.title.x = element_text(size = 20, margin = margin(t = 10)),
      axis.text.y  = element_text(size = 17, face='bold'),
      axis.text.x  = element_text(size = 17, face='bold'),
      panel.grid.major.y = element_blank(),
      panel.grid.minor.y = element_blank(),
      panel.grid.major.x = element_line(color = "grey85", linetype = "dotted"),
      panel.grid.minor.x = element_blank(),
      legend.position = "none"
    )
  
  # 저장
  if (!is.null(file_basename)) {
    if (save_png) ggsave(paste0(file_basename, ".png"), plot = p,
                         device = ragg::agg_png, width = 10, height = 7, units = "in", dpi = png_dpi)
    if (save_pdf) ggsave(paste0(file_basename, ".pdf"), plot = p,
                         device = pdf, width = 10, height = 7)
  }
  
  print(p)
  invisible(list(data = td, plot = p))
}

var_labels <- c('comment_score'="Comment Karma Score", 'delta_ratio' = "Post Author Delta Ratio", 'delta_ratio_c' = "Commenter Delta Ratio",
                'thread_size' = "Thread Size",'intuition_z_comment:intuition_z_post'='[Comment] Intuition x [Post] Intuition',
                'evidence_z_comment'='[Comment] Evidence', 'intuition_z_post' = '[Post] Intuition',
                'evidence_z_comment:Politicality'='[Comment] Evidence x Politicality', 'evidence_z_comment:evidence_z_post'='[Comment] Evidence x [Post] Evidence',
                'Politicality'='Politicality', 'intuition_z_comment:evidence_z_post'='[Comment] Intuition x [Post] Evidence',
                'evidence_z_comment:intuition_z_post'='[Comment] Evidence x [Post] Intuition',
                'intuition_z_comment'='[Comment] Intuition', 'evidence_z_comment:intuition_z_comment'='[Comment] Evidence x [Comment] Intuition',
                'comment_depth' = 'Comment Depth in Thread', 'evidence_z_post' = '[Post] Evidence')

var_labels2 <- c('comment_score'="Comment Karma Score", 'delta_ratio' = "Post Author Delta Ratio",
                'thread_size' = "Thread Size",
                'EMI_score_comment'='[Comment] EMI Score', 'EMI_score_post' = '[Post] EMI Score',
                'evidence_z_comment:Politicality'='[Comment] Evidence x Politicality', 'evidence_z_comment:evidence_z_post'='[Comment] Evidence x [Post] Evidence',
                'Politicality'='Politicality',   'comment_depth' = 'Comment Depth in Thread')

coef_plot(mod3,
          var_labels = var_labels,
          terms_drop= c("thread_size", "delta_ratio", "delta_ratio_c", "comment_depth", 'comment_score'),
          model_number = 3,
          file_basename='coefficient_plot_model3_full')


# glm 예시 (binomial, 표준화: sdX만 반영, 자동 선택)
fit_glm <- glm(am ~ hp + wt + mpg, data = mtcars, family = binomial())
coef_plot(fit_glm,
          var_labels = c(hp="Horsepower", wt="Weight", mpg="MPG"),
          title = "GLM (Logit) Coefficient Plot",
          file_png = "coef_glm.png")


ll_null <- logLik(glm(is_delta ~ 1, data = challenger, family = binomial))
ll_mod  <- logLik(mod)
ll_mod2  <- logLik(mod2)

R2_McFadden <- 1 - (as.numeric(ll_mod) / as.numeric(ll_null))
R2_McFadden <- 1 - (as.numeric(ll_mod2) / as.numeric(ll_null))
R2_McFadden


library(tidyverse)
library(dotwhisker)
library(gapminder)
dwplot(mod4)
dwplot(list(mod4, mod2)) 

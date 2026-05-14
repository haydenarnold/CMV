# ------------------------------------------------------------
# Coefficient Plot for lm / glm (binomial 등) - Standardized
# ------------------------------------------------------------
# 필요 패키지
# install.packages(c("broom","dplyr","ggplot2","forcats"))
library(broom)
library(dplyr)
library(ggplot2)
library(forcats)

library(broom)
library(dplyr)
library(ggplot2)
library(forcats)

coef_plot_std <- function(mod,
                          var_labels = NULL,
                          terms_keep = NULL,
                          terms_drop = NULL,
                          drop_intercept = TRUE,
                          conf_level = 0.95,
                          file_basename = NULL,
                          save_png = FALSE,
                          png_dpi = 300,
                          plot_width = 7,
                          plot_height = 14) {
  
  # 1) 계수/CI 추출
  td <- tidy(
    mod,
    conf.int = TRUE,
    conf.level = conf_level,
    conf.method = "wald"
  )
  
  # 2) 절편 제거
  if (drop_intercept) {
    td <- td %>% filter(term != "(Intercept)")
  }
  
  # 3) year fixed effects 제거
  td <- td %>%
    filter(
      !grepl("(^|:)C\\(year\\)", term),
      !grepl("(^|:)year", term),
      !grepl("(^|:)factor\\(year\\)", term)
    )
  
  # 4) 특정 control variables 제거
  if (!is.null(terms_drop)) {
    td <- td %>% filter(!term %in% terms_drop)
  }
  
  # 5) model matrix에서 sdX 계산
  mm <- model.matrix(mod)
  
  sdX <- rep(NA_real_, nrow(td))
  names(sdX) <- td$term
  
  for (nm in colnames(mm)) {
    if (nm == "(Intercept)") next
    if (nm %in% td$term) {
      sdX[nm] <- sd(mm[, nm], na.rm = TRUE)
    }
  }
  
  td$sdX <- sdX
  
  # 6) standardized coefficient 계산
  z <- qnorm(1 - (1 - conf_level) / 2)
  
  td <- td %>%
    mutate(
      estimate_std = estimate * sdX,
      se_std = std.error * sdX,
      ci_low_std = estimate_std - z * se_std,
      ci_high_std = estimate_std + z * se_std
    ) %>%
    filter(is.finite(estimate_std))
  
  # 7) 변수명 라벨링
  map_one <- function(x) {
    if (
      x == "Politicality1" &&
      !is.null(var_labels) &&
      !is.na(var_labels["Politicality"])
    ) {
      return(unname(var_labels["Politicality"]))
    }
    
    if (!is.null(var_labels) && !is.na(var_labels[x])) {
      return(unname(var_labels[x]))
    }
    
    x
  }
  
  td <- td %>%
    mutate(
      label = vapply(
        strsplit(term, ":", fixed = TRUE),
        function(parts) {
          paste(vapply(parts, map_one, character(1)), collapse = " × ")
        },
        character(1)
      )
    )
  
  # 8) 선택 변수만 유지
  if (!is.null(terms_keep)) {
    td <- td %>% filter(term %in% terms_keep | label %in% terms_keep)
  }
  
  # 9) 유의성 및 effect group
  td <- td %>%
    mutate(
      stars = case_when(
        p.value < 0.001 ~ "***",
        p.value < 0.01  ~ "**",
        p.value < 0.05  ~ "*",
        TRUE            ~ ""
      ),
      effect_grp = case_when(
        ci_low_std > 0  ~ "Positive Effect",
        ci_high_std < 0 ~ "Negative Effect",
        TRUE            ~ "No Clear Effect"
      )
    ) %>%
    arrange(estimate_std) %>%
    mutate(
      label_f = fct_inorder(label)
    )
  
  # 10) 색상
  colmap <- c(
    "Positive Effect" = "#4D4D4D",
    "Negative Effect" = "#9E9E9E",
    "No Clear Effect" = "#D9D9D9"
  )
  
  # 11) Plot
  p <- ggplot(td, aes(y = label_f)) +
    geom_vline(
      xintercept = 0,
      linetype = "dashed",
      color = "grey50",
      linewidth = 0.7
    ) +
    geom_errorbarh(
      aes(xmin = ci_low_std, xmax = ci_high_std, color = effect_grp),
      height = 0.12,
      linewidth = 0.8
    ) +
    geom_point(
      aes(x = estimate_std, color = effect_grp),
      shape = 16,
      size = 3.2
    ) +
    geom_text(
      aes(
        x = estimate_std,
        label = stars,
        hjust = ifelse(estimate_std >= 0, -0.45, 1.25)
      ),
      size = 5,
      color = "black",
      vjust = 0.35,
      show.legend = FALSE
    ) +
    scale_color_manual(values = colmap) +
    scale_x_continuous(
      expand = expansion(mult = c(0.08, 0.12))
    ) +
    labs(
      x = expression("Standardized Coefficient (" * beta * "*)"),
      y = "Variables"
    ) +
    theme_minimal(base_family = "Helvtica") +
    theme(
      axis.title.y = element_text(size = 20, margin = margin(r = 10)),
      axis.title.x = element_text(size = 20, margin = margin(t = 10)),
      axis.text.y  = element_text(size = 17),
      axis.text.x  = element_text(size = 17),
      panel.grid.major.y = element_blank(),
      panel.grid.minor.y = element_blank(),
      panel.grid.major.x = element_line(color = "grey85", linetype = "dotted"),
      panel.grid.minor.x = element_blank(),
      legend.position = "none"
    )
  
  # 12) 저장
  if (!is.null(file_basename) && save_png) {
    ggsave(
      paste0(file_basename, ".png"),
      plot = p,
      device = ragg::agg_png,
      width = plot_width,
      height = plot_height,
      units = "in",
      dpi = png_dpi
    )
  }
  
  print(p)
  invisible(list(data = td, plot = p))
}

var_labels <- c('comment_score'="Comment Karma Score", 'delta_ratio' = "Post Author Delta Ratio", 'delta_ratio_c' = "Commenter Delta Ratio",
                'thread_size' = "Thread Size",'intuition_z_comment:intuition_z_post'='(Comm,Int) x (Post,Int)',
                'evidence_z_comment'='(Comm,Evi)', 'intuition_z_post' = '(Post,Int)',
                'evidence_z_comment:Politicality'='(Comm,Evi) x Politicality', 'evidence_z_comment:evidence_z_post'='(Comm,Evi) x (Post,Evi)',
                'Politicality'='Politicality', 'intuition_z_comment:evidence_z_post'='(Comm,Int) x (Post,Evi)',
                'evidence_z_comment:intuition_z_post'='(Comm,Evi) x (Post,Int)',
                'intuition_z_comment'='(Comm,Int)', 'evidence_z_comment:intuition_z_comment'='(Comm,Evi) x (Comm,Int)',
                'comment_depth' = 'Comment Depth in Thread', 'evidence_z_post' = '(Post,Evi)')

var_labels2 <- c('comment_score'="Comment Karma Score", 'delta_ratio' = "Post Author Delta Ratio",
                 'thread_size' = "Thread Size",
                 'EMI_score_comment'='[Comment] EMI Score', 'EMI_score_post' = '[Post] EMI Score',
                 'evidence_z_comment:Politicality'='[Comment] Evidence x Politicality', 'evidence_z_comment:evidence_z_post'='[Comment] Evidence x [Post] Evidence',
                 'Politicality'='Politicality',   'comment_depth' = 'Comment Depth in Thread')

options(repr.plot.width = 7, repr.plot.height = 14)
coef_plot(mod3,
          var_labels = var_labels,
          terms_drop= c("thread_size", "delta_ratio", 
                        "delta_ratio_c", "comment_depth", 'comment_score'),
          model_number = 3,
          file_basename=NULL)

coef_plot_std(
  mod3,
  var_labels = var_labels,
  terms_drop = c(
    "thread_size",
    "delta_ratio",
    "delta_ratio_c",
    "comment_depth",
    "comment_score"
  ),
  file_basename = NULL
)

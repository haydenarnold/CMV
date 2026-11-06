
library(arrow)
library(dplyr)
library(ggeffects)
library(ggplot2)
library(patchwork)

# ----------------------------------
# 0. 데이터 및 변수 설정
# ----------------------------------
challenger <- read_feather(
  "/Users/juheechoi/Desktop/CMV/dataset/challenger_3.feather"
)

challenger <- challenger %>%
  mutate(
    year = factor(year),
    year = relevel(year, ref = "2013"),
    Politicality = factor(Politicality)
  )

# ----------------------------------
# 1. Logistic regression
# ----------------------------------
formula_str3 <- is_delta ~
  evidence_z_comment * Politicality +
  intuition_z_comment * Politicality +
  evidence_z_comment * evidence_z_post +
  intuition_z_comment * intuition_z_post +
  evidence_z_comment * intuition_z_post +
  intuition_z_comment * evidence_z_post +
  evidence_z_comment * intuition_z_comment +
  thread_size + delta_ratio + delta_ratio_c +
  year + comment_depth + comment_score

mod3 <- glm(
  formula_str3,
  data = challenger,
  family = binomial(link = "logit")
)

# 모델에 실제 사용된 factor 수준 확인
mf <- model.frame(mod3)

print(
  sapply(
    mf[c("year", "Politicality")],
    function(x) nlevels(droplevels(x))
  )
)

# ----------------------------------
# 2. Mean ± 1 SD
# 모델에 실제 사용된 표본 기준
# ----------------------------------
m <- mean(mf$evidence_z_comment)
s <- sd(mf$evidence_z_comment)

if (!is.finite(s) || s == 0) {
  qs <- as.numeric(quantile(
    mf$evidence_z_comment,
    probs = c(.16, .50, .84)
  ))
} else {
  qs <- c(m - s, m, m + s)
}

stopifnot(length(unique(qs)) == 3)

# 전체 관측 범위를 150개 지점으로 표시
# [all]보다 계산량을 줄이면서 매끄러운 선 생성
evi_seq <- seq(
  min(mf$evidence_z_comment),
  max(mf$evidence_z_comment),
  length.out = 150
)

int_seq <- seq(
  min(mf$intuition_z_comment),
  max(mf$intuition_z_comment),
  length.out = 150
)

# ----------------------------------
# 3. Predicted probabilities
# ----------------------------------

# Evidence × Politicality
pdat_evi <- ggpredict(
  mod3,
  terms = list(
    evidence_z_comment = evi_seq,
    Politicality = levels(mf$Politicality)
  ),
  ci_level = 0.95
)

# Intuition × Politicality
pdat_int <- ggpredict(
  mod3,
  terms = list(
    intuition_z_comment = int_seq,
    Politicality = levels(mf$Politicality)
  ),
  ci_level = 0.95
)

# Evidence × Intuition
# Evidence: Mean-1SD, Mean, Mean+1SD
pdat_mix <- ggpredict(
  mod3,
  terms = list(
    intuition_z_comment = int_seq,
    evidence_z_comment = as.numeric(qs)
  ),
  ci_level = 0.95
)

# 확인
print(head(pdat_mix))
print(unique(pdat_mix$group))

# ----------------------------------
# 4. 공통 Y축
# ----------------------------------
y_min <- min(
  pdat_evi$conf.low,
  pdat_int$conf.low,
  pdat_mix$conf.low,
  na.rm = TRUE
)

y_max <- max(
  pdat_evi$conf.high,
  pdat_int$conf.high,
  pdat_mix$conf.high,
  na.rm = TRUE
)

y_lim <- c(
  max(0, y_min - 0.01),
  min(1, y_max + 0.01)
)

# ----------------------------------
# 5. 색상
# ----------------------------------

pol_groups <- unique(as.character(pdat_evi$group))

stopifnot(length(pol_groups) == 2)

pol_palette <- setNames(
  c("#1B9E77", "#D95F02"),
  pol_groups
)

pol_labels <- c(
  "Apolitical (0)",
  "Political (1)"
)

mix_groups <- unique(as.character(pdat_mix$group))

stopifnot(length(mix_groups) == 3)

mix_palette <- setNames(
  c("#9ECAE1", "#3182BD", "#08519C"),
  mix_groups
)

mix_labels <- c(
  "Mean - 1 SD",
  "Mean",
  "Mean + 1 SD"
)

# ----------------------------------
# 6. 공통 테마
# ----------------------------------
common_theme <- theme_minimal(base_size = 14) +
  theme(
    plot.title = element_text(
      hjust = 0.5, size = 16, face = "bold"
    ),
    axis.title.x = element_text(
      size = 13, face = "bold",
      margin = margin(t = 8)
    ),
    axis.title.y = element_text(
      size = 13, face = "bold",
      margin = margin(r = 8)
    ),
    axis.text.x = element_text(
      size = 11, face = "bold"
    ),
    axis.text.y = element_text(
      size = 11, face = "bold"
    ),
    panel.grid.major.y = element_line(
      color = "grey88", linewidth = 0.4
    ),
    panel.grid.minor = element_blank(),
    panel.grid.major.x = element_line(
      color = "grey90",
      linetype = "dotted",
      linewidth = 0.4
    ),
    legend.position = "bottom",
    legend.direction = "horizontal",
    legend.title = element_text(
      size = 11, face = "bold"
    ),
    legend.text = element_text(size = 10),
    legend.key.width = unit(1.2, "cm"),
    plot.margin = margin(8, 8, 8, 8)
  )

# ----------------------------------
# 7. 그래프 생성 함수
# ----------------------------------
make_plot <- function(
    dat, title, xlab, palette,
    labels, legend_title,
    show_y = TRUE,
    show_legend = TRUE
) {
  
  p <- ggplot(
    dat,
    aes(
      x = x,
      y = predicted,
      color = group,
      fill = group
    )
  ) +
    geom_ribbon(
      aes(ymin = conf.low, ymax = conf.high),
      alpha = 0.14,
      colour = NA
    ) +
    geom_line(linewidth = 1.1) +
    scale_color_manual(
      values = palette,
      breaks = names(palette),
      labels = labels
    ) +
    scale_fill_manual(
      values = palette,
      breaks = names(palette),
      labels = labels
    ) +
    coord_cartesian(ylim = y_lim) +
    labs(
      title = title,
      x = xlab,
      y = if (show_y) {
        "Predicted Probability of Receiving Delta"
      } else {
        NULL
      },
      color = legend_title,
      fill = legend_title
    ) +
    common_theme +
    guides(
      color = guide_legend(
        nrow = 1,
        byrow = TRUE,
        title.position = "top"
      ),
      fill = "none"
    )
  
  if (!show_legend) {
    p <- p + theme(legend.position = "none")
  }
  
  return(p)
}

# ----------------------------------
# 8. 세 개의 Plot
# ----------------------------------

p_evi <- make_plot(
  pdat_evi,
  title = "Evidence × Politicality",
  xlab = "Comment Evidence Score",
  palette = pol_palette,
  labels = pol_labels,
  legend_title = "Politicality",
  show_y = TRUE,
  show_legend = TRUE
)

p_int <- make_plot(
  pdat_int,
  title = "Intuition × Politicality",
  xlab = "Comment Intuition Score",
  palette = pol_palette,
  labels = pol_labels,
  legend_title = "Politicality",
  show_y = FALSE,
  show_legend = FALSE
)

p_mix <- make_plot(
  pdat_mix,
  title = "Evidence × Intuition",
  xlab = "Comment Intuition Score",
  palette = mix_palette,
  labels = mix_labels,
  legend_title = "Comment Evidence Score",
  show_y = FALSE,
  show_legend = TRUE
)

# ----------------------------------
# 9. 그래프 결합
# ----------------------------------
combined_plot <- (
  p_evi + p_int + p_mix
) +
  plot_layout(
    ncol = 3,
    widths = c(1, 1, 1)
  ) +
  plot_annotation(
    tag_levels = "A",
    theme = theme(
      plot.tag = element_text(
        size = 15,
        face = "bold"
      )
    )
  )

print(combined_plot)

# ----------------------------------
# 10. 저장
# ----------------------------------
ggsave(
  "interaction_combined_plot.png",
  plot = combined_plot,
  width = 18,
  height = 6.5,
  dpi = 400,
  bg = "white"
)





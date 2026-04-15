# -----------------------------
# 1. Mean ± 1 SD 계산
# -----------------------------
m <- mean(challenger$evidence_z_comment, na.rm = TRUE)
s <- sd(challenger$evidence_z_comment, na.rm = TRUE)

if (!is.finite(s) || s == 0) {
  qs <- quantile(challenger$evidence_z_comment, c(.16, .50, .84), na.rm = TRUE)
} else {
  qs <- c(m - s, m, m + s)
}

# -----------------------------
# 2. 예측값 데이터 생성
# -----------------------------
pdat_evi <- ggpredict(mod3, terms = c("evidence_z_comment [all]", "Politicality"))
pdat_int <- ggpredict(mod3, terms = c("intuition_z_comment [all]", "Politicality"))
pdat_mix <- ggpredict(
  mod3,
  terms = c(
    "intuition_z_comment [all]",
    sprintf("evidence_z_comment [%.4f, %.4f, %.4f]", qs[1], qs[2], qs[3])
  )
)

# -----------------------------
# 3. 공통 y축 범위
# -----------------------------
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

# -----------------------------
# 4. 논문 스타일 색상 정의
# -----------------------------
# Politicality: 차분한 블루/브라운 계열
pol_cols  <- c("0" = "#1B9E77", "1" = "#D95F02")
pol_fills <- c("0" = "#1B9E77", "1" = "#D95F02")

# Evidence level: 같은 계열 안에서 3단계
mix_cols  <- c(
  "[-0.9999]" = "#9ECAE1",  # placeholder 방지용 아님, 실제 group 값은 아래에서 scale labels만 씀
  "[0]"       = "#3182BD",
  "[0.9999]"  = "#08519C"
)

# ggpredict group 값이 실제 숫자 문자열로 들어오므로
# 안전하게 unique 순서 기준으로 매핑
mix_groups <- unique(pdat_mix$group)
mix_palette <- setNames(c("#9ECAE1", "#3182BD", "#08519C"), mix_groups)
mix_fillpal <- setNames(c("#9ECAE1", "#3182BD", "#08519C"), mix_groups)

# Politicality group도 안전하게 매핑
pol_groups <- unique(pdat_evi$group)
pol_palette <- setNames(c("#1B9E77", "#D95F02"), pol_groups)
pol_fillpal <- setNames(c("#1B9E77", "#D95F02"), pol_groups)

# -----------------------------
# 5. 공통 theme
# -----------------------------
common_theme <- theme_minimal(base_size = 14) +
  theme(
    plot.title = element_text(hjust = 0.5, size = 16, face = "bold"),
    axis.title.x = element_text(size = 13, face = "bold", margin = margin(t = 8)),
    axis.title.y = element_text(size = 13, face = "bold", margin = margin(r = 8)),
    axis.text.x  = element_text(size = 11, face = "bold"),
    axis.text.y  = element_text(size = 11, face = "bold"),
    panel.grid.major.y = element_line(color = "grey88", linewidth = 0.4),
    panel.grid.minor.y = element_blank(),
    panel.grid.major.x = element_line(color = "grey90", linetype = "dotted", linewidth = 0.4),
    panel.grid.minor.x = element_blank(),
    legend.position = "bottom",
    legend.direction = "horizontal",
    legend.box = "horizontal",
    legend.title = element_text(size = 11, face = "bold"),
    legend.text = element_text(size = 10),
    legend.key.width = unit(1.2, "cm"),
    legend.spacing.x = unit(0.25, "cm"),
    plot.margin = margin(8, 8, 8, 8)
  )

# -----------------------------
# 6. p_evi
# -----------------------------
p_evi <- ggplot(pdat_evi, aes(x = x, y = predicted, color = group, fill = group)) +
  geom_ribbon(aes(ymin = conf.low, ymax = conf.high),
              alpha = 0.14, colour = NA) +
  geom_line(linewidth = 1.1) +
  labs(
    title = "Evidence × Politicality",
    x = "Comment Evidence Score",
    y = "Predicted Probability of Receiving Delta",
    color = "Politicality",
    fill = "Politicality"
  ) +
  scale_color_manual(
    values = pol_palette,
    labels = c("Apolitical (0)", "Political (1)")
  ) +
  scale_fill_manual(
    values = pol_fillpal,
    labels = c("Apolitical (0)", "Political (1)")
  ) +
  coord_cartesian(ylim = y_lim) +
  guides(
    color = guide_legend(
      nrow = 1,
      byrow = TRUE,
      title.position = "top",
      label.position = "right"
    ),
    fill = "none"
  ) +
  common_theme

# -----------------------------
# 7. p_int
# -----------------------------
p_int <- ggplot(pdat_int, aes(x = x, y = predicted, color = group, fill = group)) +
  geom_ribbon(aes(ymin = conf.low, ymax = conf.high),
              alpha = 0.14, colour = NA) +
  geom_line(linewidth = 1.1) +
  labs(
    title = "Intuition × Politicality",
    x = "Comment Intuition Score",
    y = "Predicted Probability of Receiving Delta",
    color = "Politicality",
    fill = "Politicality"
  ) +
  scale_color_manual(
    values = pol_palette,
    labels = c("Apolitical (0)", "Political (1)")
  ) +
  scale_fill_manual(
    values = pol_fillpal,
    labels = c("Apolitical (0)", "Political (1)")
  ) +
  coord_cartesian(ylim = y_lim) +
  guides(
    color = "none",
    fill  = "none"
  ) +
  common_theme +
  theme(
    axis.title.y = element_blank()
  )

# -----------------------------
# 8. p (Evidence × Intuition)
# -----------------------------
p <- ggplot(pdat_mix, aes(x = x, y = predicted, color = group, fill = group)) +
  geom_ribbon(aes(ymin = conf.low, ymax = conf.high),
              alpha = 0.14, colour = NA) +
  geom_line(linewidth = 1.1) +
  labs(
    title = "Evidence × Intuition",
    x = "Comment Intuition Score",
    y = "Predicted Probability of Receiving Delta",
    color = "Comment Evidence Score",
    fill = "Comment Evidence Score"
  ) +
  scale_color_manual(
    values = mix_palette,
    labels = c("Mean - 1 SD", "Mean", "Mean + 1 SD")
  ) +
  scale_fill_manual(
    values = mix_fillpal,
    labels = c("Mean - 1 SD", "Mean", "Mean + 1 SD")
  ) +
  coord_cartesian(ylim = y_lim) +
  guides(
    color = guide_legend(
      nrow = 1,
      byrow = TRUE,
      title.position = "top",
      label.position = "right"
    ),
    fill = "none"
  ) +
  common_theme +
  theme(
    axis.title.y = element_blank()
  )

# -----------------------------
# 9. 결합
# -----------------------------
combined_plot <- (p_evi + p_int + p) +
  plot_layout(ncol = 3, widths = c(1, 1, 1)) +
  plot_annotation(
    #title = "Predicted Probability of Persuasive Success Across Interaction Effects",
    tag_levels = "A",
    theme = theme(
      plot.title = element_text(size = 19, face = "bold", hjust = 0.5),
      plot.tag = element_text(size = 15, face = "bold")
    )
  )

combined_plot

ggsave(
  "interaction_combined_plot.png",
  combined_plot,
  width = 18,
  height = 6.5,
  dpi = 400,
  bg = "white"
)

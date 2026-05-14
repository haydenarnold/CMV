library(arrow); library(readr); library(dplyr)
library(ggeffects); library(ggplot2)
library(ggtext)
challenger <- read_feather('/Users/juheechoi/Desktop/CMV/dataset/challenger_3.feather')

# factor/범주형 세팅 (연속형은 그대로)
# year를 범주로, baseline을 2013으로 고정
challenger <- challenger %>%
  mutate(
    year = factor(year),
    year = relevel(year, ref = "2013"),
    Politicality   = as.factor(Politicality),      # 0/1 이면 factor로 두고 대비
    # Hardness, Controversiality가 연속이면 as.numeric 유지
    # is_delta가 0/1이면 그대로 사용
  )
challenger <- challenger %>% rename(EMI_score_comment = evidence_minus_intuition_score_comment, 
                                    EMI_score_post=evidence_minus_intuition_score_post)
# Politicality 변수를 factor로 변환
challenger$Politicality <- as.factor(challenger$Politicality)
challenger$Politicality <- factor(challenger$Politicality)
challenger$year_f <- factor(challenger$year)

# 변환 후 레벨 확인
levels(challenger$Politicality)

challenger <- challenger %>%
  mutate(Politicality = as.numeric(as.character(Politicality)))

formula_str <- is_delta ~ evidence_z_comment * Politicality +
  intuition_z_comment * Politicality + evidence_z_comment * evidence_z_post + intuition_z_comment * intuition_z_post + evidence_z_comment * intuition_z_post + intuition_z_comment * evidence_z_post + thread_size + delta_ratio + factor(year) + comment_depth + comment_score

mod1 <- glm(formula_str, data = challenger, family = binomial(link = "logit"))

formula_str2 <- is_delta ~ EMI_score_comment * Politicality + EMI_score_comment * EMI_score_post + thread_size + delta_ratio + C(year) + comment_depth + comment_score
mod2 <- glm(formula_str2, data = challenger, family = binomial(link = "logit"))

formula_str3 <- is_delta ~ evidence_z_comment * Politicality +
  intuition_z_comment * Politicality + evidence_z_comment * evidence_z_post + 
  intuition_z_comment * intuition_z_post + evidence_z_comment * intuition_z_post + 
  intuition_z_comment * evidence_z_post + evidence_z_comment * intuition_z_comment +
  thread_size + delta_ratio + delta_ratio_c +
  year_f + comment_depth + comment_score
formula_str3 <- is_delta ~ evidence_z_comment * Politicality +
  intuition_z_comment * Politicality + evidence_z_comment * evidence_z_post + 
  intuition_z_comment * intuition_z_post + evidence_z_comment * intuition_z_post + 
  intuition_z_comment * evidence_z_post + evidence_z_comment * intuition_z_comment +
  thread_size + delta_ratio + delta_ratio_c +
  C(year) + comment_depth + comment_score

mod3 <- glm(formula_str3, data = challenger, family = binomial(link = "logit"))

pdat <- ggpredict(mod1, terms = c("evidence_z_comment [all]", "Politicality"))
pdat <- ggpredict(mod2, terms = c("EMI_score_comment [all]", "Politicality"))


library(ggeffects)
library(ggplot2)
library(patchwork)

# 1. Evidence x Politicality
pdat_evi <- ggpredict(mod3, terms = c("evidence_z_comment [all]", "Politicality"))

p_evi <- ggplot(pdat_evi, aes(x = x, y = predicted, color = group)) +
  geom_line(size = 1.2) +
  geom_ribbon(
    aes(ymin = conf.low, ymax = conf.high, fill = group),
    alpha = 0.15, colour = NA
  ) +
  labs(
    title = "[Comment] Evidence × Politicality",
    x = "[Comment] Evidence",
    y = bquote(bold("Probability of Receiving Delta (" * Delta * ")")),
    color = "Politicality",
    fill = "Politicality"
  ) +
  theme_minimal(base_size = 15) +
  theme(
    plot.title   = element_text(hjust = 0.5, size = 23, face = "bold"),
    axis.title.y = element_text(size = 20, margin = margin(r = 10)),
    axis.title.x = element_text(size = 20, margin = margin(t = 10), face = "bold"),
    axis.text.y  = element_text(size = 17, face = "bold"),
    axis.text.x  = element_text(size = 17, face = "bold"),
    panel.grid.major.y = element_blank(),
    panel.grid.minor.y = element_blank(),
    panel.grid.major.x = element_line(color = "grey85", linetype = "dotted"),
    panel.grid.minor.x = element_blank(),
    legend.title = element_text(size = 15, face = "bold"),
    legend.text = element_text(size = 15)#, face = "bold")
  )

# 2. Comment x Comment interaction 
# 안전한 대표값(평균과 ±1 SD) 계산
m <- mean(challenger$evidence_z_comment, na.rm = TRUE)
s <- sd(challenger$evidence_z_comment, na.rm = TRUE)

# SD가 0이거나 NA면 퍼센타일 사용
if (!is.finite(s) || s == 0) {
  qs <- quantile(dat$x2, c(.16, .50, .84), na.rm = TRUE)
} else {
  qs <- c(m - s, m, m + s)
}


# x 구간도 명시
xmin <- min(challenger$intuition_z_comment, na.rm = TRUE)
xmax <- max(challenger$intuition_z_comment, na.rm = TRUE)

pdat <- ggpredict(
  mod3,
  terms = c(
    sprintf("intuition_z_comment [all]"),
    sprintf("evidence_z_comment [%.4f, %.4f, %.4f]", qs[1], qs[2], qs[3])
  )
)

p_inter <- ggplot(pdat, aes(x = x, y = predicted, color = group)) +
  geom_line(size = 1.2) +
  geom_ribbon(
    aes(ymin = conf.low, ymax = conf.high, fill = group),
    alpha = 0.15, colour = NA
  ) +
  scale_color_discrete(
    labels = c("Mean - 1 SD", "Mean", "Mean + 1 SD")
  ) +
  scale_fill_discrete(
    labels = c("Mean - 1 SD", "Mean", "Mean + 1 SD")
  ) +
  labs(
    title = "[Comment] Evidence × [Comment] Intuition",
    x = "[Comment] Evidence",
    y = NULL,
    color = "[Comment] Intuition",
    fill = "[Comment] Intuition"
  ) +
  theme_minimal(base_size = 15) +
  theme(
    plot.title   = element_text(hjust = 0.5, size = 23, face = "bold"),
    axis.title.y = element_blank(),
    axis.title.x = element_text(size = 20, margin = margin(t = 10), face = "bold"),
    axis.text.y  = element_text(size = 17, face = "bold"),
    axis.text.x  = element_text(size = 17, face = "bold"),
    panel.grid.major.y = element_blank(),
    panel.grid.minor.y = element_blank(),
    panel.grid.major.x = element_line(color = "grey85", linetype = "dotted"),
    panel.grid.minor.x = element_blank(),
    legend.title = element_text(size = 15, face = "bold"),
    legend.text = element_text(size = 15)#, face = "bold")
  )
p_inter

# 2. Comment x Post (evidence) interaction 
# 안전한 대표값(평균과 ±1 SD) 계산
evi_low  <- "#E6A0AA"  # Mean - 1 SD: light red
evi_mid  <- "#b51127"  # Mean
evi_high <- "#6F0717"  # Mean + 1 SD: dark red


m <- mean(challenger$evidence_z_post, na.rm = TRUE)
s <- sd(challenger$evidence_z_post, na.rm = TRUE)

# SD가 0이거나 NA면 퍼센타일 사용
qs <- c(m - s, m, m + s)


# x 구간도 명시
xmin <- min(challenger$intuition_z_comment, na.rm = TRUE)
xmax <- max(challenger$intuition_z_comment, na.rm = TRUE)

pdat <- ggpredict(
  mod3,
  terms = c(
    sprintf("intuition_z_comment [all]"),
    sprintf("evidence_z_post [%.4f, %.4f, %.4f]", qs[1], qs[2], qs[3])
  ),
  
)


p_evi <- ggplot(pdat, aes(x = x, y = predicted, color = group)) +
  geom_line(size = 1.2) +
  geom_ribbon(
    aes(ymin = conf.low, ymax = conf.high, fill = group),
    alpha = 0.15, colour = NA
  ) +
  scale_color_manual(
    values = c(
      evi_low,
      evi_mid,
      evi_high
    ),
    labels = c("Mean - 1 SD", "Mean", "Mean + 1 SD")
  ) +
  scale_fill_manual(
    values = c(
      evi_low,
      evi_mid,
      evi_high
    ),
    labels = c("Mean - 1 SD", "Mean", "Mean + 1 SD")
  ) +
  labs(
    #title = "[Comment] Evidence × [Post] Evidence",
    x = "Comment Intuition",
    y = bquote("Probability of Receiving Delta (" * Delta * ")"),
    color = "Post Evidence",
    fill = "Post Evidence"
  ) +
  theme_minimal(base_size = 15) +
  theme(
    plot.title   = element_text(hjust = 0.5, size = 23, face = "bold"),
    axis.title.y = element_text(size = 20, margin = margin(t = 10)),
    axis.title.x = element_text(size = 20, margin = margin(t = 10)),
    axis.text.y  = element_text(size = 17),
    axis.text.x  = element_text(size = 17),
    panel.grid.major.y = element_blank(),
    panel.grid.minor.y = element_blank(),
    panel.grid.major.x = element_line(color = "grey85", linetype = "dotted"),
    panel.grid.minor.x = element_blank(),
    legend.title           = element_text(size = 20),
    legend.text            = element_text(size = 20),
    legend.position        = "inside",
    legend.position.inside = c(0.80, 0.88),
    legend.background      = element_blank(),
    legend.box.background  = element_blank()
  )
p_evi
ggsave("int_evi.png", plot = p_evi,
       device = ragg::agg_png, width = 7, height = 7, units = "in", dpi = 300)

#### 3. Comment x Post (intuition) interaction 
int_low  <- "#9BB9E8"   # Mean - 1 SD
int_mid  <- "#08429a"   # Mean
int_high <- "#04265C"   # Mean + 1 SD

# 안전한 대표값(평균과 ±1 SD) 계산
m <- mean(challenger$intuition_z_post, na.rm = TRUE)
s <- sd(challenger$intuition_z_post, na.rm = TRUE)

# SD가 0이거나 NA면 퍼센타일 사용
if (!is.finite(s) || s == 0) {
  qs <- quantile(dat$x2, c(.16, .50, .84), na.rm = TRUE)
} else {
  qs <- c(m - s, m, m + s)
}


# x 구간도 명시
xmin <- min(challenger$intuition_z_comment, na.rm = TRUE)
xmax <- max(challenger$intuition_z_comment, na.rm = TRUE)

pdat <- ggpredict(
  mod3,
  terms = c(
    sprintf("intuition_z_comment [all]"),
    sprintf("intuition_z_post [%.4f, %.4f, %.4f]", qs[1], qs[2], qs[3])
  )
)

p_int <- ggplot(pdat, aes(x = x, y = predicted, color = group)) +
  geom_line(size = 1.2) +
  geom_ribbon(
    aes(ymin = conf.low, ymax = conf.high, fill = group),
    alpha = 0.15, colour = NA
  ) +
  scale_color_manual(
    values = c(
      int_low,
      int_mid,
      int_high
    ),
    labels = c("Mean - 1 SD", "Mean", "Mean + 1 SD")
  ) +
  scale_fill_manual(
    values = c(
      int_low,
      int_mid,
      int_high
    ),
    labels = c("Mean - 1 SD", "Mean", "Mean + 1 SD")
  ) +
  labs(
    #title = "[Comment] Evidence × [Post] Evidence",
    x = "Comment Intuition",
    y = bquote("Probability of Receiving Delta (" * Delta * ")"),
    color = "Post Intuition",
    fill = "Post Intuition"
  ) +
  theme_minimal(base_size = 15) +
  theme(
    plot.title   = element_text(hjust = 0.5, size = 23, face = "bold"),
    axis.title.y = element_text(size = 20, margin = margin(t = 10)),
    axis.title.x = element_text(size = 20, margin = margin(t = 10)),
    axis.text.y  = element_text(size = 17),
    axis.text.x  = element_text(size = 17),
    panel.grid.major.y = element_blank(),
    panel.grid.minor.y = element_blank(),
    panel.grid.major.x = element_line(color = "grey85", linetype = "dotted"),
    panel.grid.minor.x = element_blank(),
    legend.title           = element_text(size = 20),
    legend.text            = element_text(size = 20),
    legend.position        = "inside",
    legend.position.inside = c(0.80, 0.88),
    legend.background      = element_blank(),
    legend.box.background  = element_blank()
  )
options(repr.plot.width = 7, repr.plot.height = 7)
p_int
ggsave("int_int_2.png", plot = p_int,
       device = ragg::agg_png, width = 10, height = 10, units = "in", dpi = 300)

# 3. 두 plot을 좌우로 붙이고 legend는 하나만 표시
p_combined <- p_evi + p_inter +
  plot_layout(ncol = 2, guides = "collect") 

p_combined



# 공통 y축 범위 계산
y_min <- min(c(pdat_evi$conf.low, pdat$conf.low), na.rm = TRUE)
y_max <- max(c(pdat_evi$conf.high, pdat$conf.high), na.rm = TRUE)

# evidence plot
p_evi_2 <- ggplot(pdat_evi, aes(x = x, y = predicted, color = group)) +
  geom_line(size = 1.2) +
  geom_ribbon(aes(ymin = conf.low, ymax = conf.high, fill = group),
              alpha = 0.15, colour = NA) +
  labs(
    title = "[Comment] Evidence × Politicality",
    x = "[Comment] Evidence",
    y = "Probability of Receiving Delta",
    color = "Politicality",
    fill = "Politicality"
  ) +
  coord_cartesian(ylim = c(y_min, y_max)) +
  theme_minimal(base_size = 15)

# interaction plot
p_inter_2 <- ggplot(pdat, aes(x = x, y = predicted, color = group)) +
  geom_line(size = 1.2) +
  geom_ribbon(aes(ymin = conf.low, ymax = conf.high, fill = group),
              alpha = 0.15, colour = NA) +
  labs(
    title = "[Comment] Evidence × [Comment] Intuition",
    x = "[Comment] Evidence",
    y = NULL,
    color = "[Comment] Intuition",
    fill = "[Comment] Intuition"
  ) +
  coord_cartesian(ylim = c(y_min, y_max)) +
  theme_minimal(base_size = 15)

# 결합
p_combined <- p_evi_2 + p_inter_2 +
  plot_layout(ncol = 2, guides = "collect")

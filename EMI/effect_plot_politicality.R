library(ggplot2)
library(ggeffects)
library(dplyr)

evidence_color  <- "#b51127"
intuition_color <- "#08429a"

pdat_evi <- ggpredict(mod3, terms = c("evidence_z_comment [all]", "Politicality")) %>%
  as.data.frame() %>%
  mutate(variable = "Evidence")

pdat_int <- ggpredict(mod3, terms = c("intuition_z_comment [all]", "Politicality")) %>%
  as.data.frame() %>%
  mutate(variable = "Intuition")

pdat_all <- bind_rows(pdat_evi, pdat_int) %>%
  mutate(politicality_label = ifelse(group == "1", "Political", "Non-Political"))

d_evi_nonpol <- filter(pdat_all, variable == "Evidence",  politicality_label == "Non-Political")
d_evi_pol    <- filter(pdat_all, variable == "Evidence",  politicality_label == "Political")
d_int_nonpol <- filter(pdat_all, variable == "Intuition", politicality_label == "Non-Political")
d_int_pol    <- filter(pdat_all, variable == "Intuition", politicality_label == "Political")

p_combined <- ggplot() +
  
  # ribbon
  geom_ribbon(data = d_evi_nonpol,
              aes(x = x, ymin = conf.low, ymax = conf.high),
              fill = evidence_color, alpha = 0.07, colour = NA) +
  geom_ribbon(data = d_int_nonpol,
              aes(x = x, ymin = conf.low, ymax = conf.high),
              fill = intuition_color, alpha = 0.07, colour = NA) +
  geom_ribbon(data = d_evi_pol,
              aes(x = x, ymin = conf.low, ymax = conf.high),
              fill = evidence_color, alpha = 0.30, colour = NA) +
  geom_ribbon(data = d_int_pol,
              aes(x = x, ymin = conf.low, ymax = conf.high),
              fill = intuition_color, alpha = 0.30, colour = NA) +
  
  # line
  geom_line(data = d_evi_nonpol,
            aes(x = x, y = predicted),
            color = evidence_color, linetype = "dotted", size = 1.2) +   # solid → dotted
  geom_line(data = d_int_nonpol,
            aes(x = x, y = predicted),
            color = intuition_color, linetype = "dotted", size = 1.2) +  # solid → dotted
  geom_line(data = d_evi_pol,
            aes(x = x, y = predicted),
            color = evidence_color, linetype = "solid", size = 1.2) +    # dotted → solid
  geom_line(data = d_int_pol,
            aes(x = x, y = predicted),
            color = intuition_color, linetype = "solid", size = 1.2) +   # dotted → solid
  
  scale_linetype_manual(
    name   = "Politicality",
    values = c("Non-Political" = "dotted", "Political" = "solid")        # 순서 변경
  ) +
  
  # dummy geom for legend
  geom_line(data = data.frame(x = NA_real_, y = NA_real_, variable = "Evidence",  pol = "Non-Political"),
            aes(x = x, y = y, color = variable, linetype = pol)) +
  geom_line(data = data.frame(x = NA_real_, y = NA_real_, variable = "Intuition", pol = "Non-Political"),
            aes(x = x, y = y, color = variable, linetype = pol)) +
  geom_line(data = data.frame(x = NA_real_, y = NA_real_, variable = "Evidence",  pol = "Political"),
            aes(x = x, y = y, color = variable, linetype = pol)) +
  geom_line(data = data.frame(x = NA_real_, y = NA_real_, variable = "Intuition", pol = "Political"),
            aes(x = x, y = y, color = variable, linetype = pol)) +
  
  scale_color_manual(
    name   = "Variable",
    values = c("Evidence" = evidence_color, "Intuition" = intuition_color)
  ) +
  scale_linetype_manual(
    name   = "Politicality",
    values = c("Non-Political" = "solid", "Political" = 3)
  ) +
  
  labs(
    x        = "Comment Score",
    y        = bquote("Probability of Receiving Delta (" * Delta * ")"),
    color    = "Variable",
    linetype = "Politicality"
  ) +
  
  guides(
    color = guide_legend(
      override.aes = list(
        linewidth = 2,
        linetype  = c("solid", "solid")
      )
    ),
    linetype = guide_legend(
      override.aes = list(
        linewidth = 2,
        linetype  = c("solid", 'dotted'),   # Non-Political: solid, Political: dotted(3)
        color     = c("grey50", "grey20"),  # Non-Political: 연하게, Political: 진하게
        alpha     = c(0.5, 1.0)
      )
    )
  ) +
  
  theme_minimal(base_size = 15, base_family = 'Arial') +
  theme(
    axis.title.y       = element_text(size = 20, margin = margin(r = 10)),
    axis.title.x       = element_text(size = 20, margin = margin(t = 10)),
    axis.text.y        = element_text(size = 17),
    axis.text.x        = element_text(size = 17),
    panel.grid.major.y = element_blank(),
    panel.grid.minor.y = element_blank(),
    panel.grid.major.x = element_line(color = "grey85", linetype = 'dotted'),
    panel.grid.minor.x = element_blank(),
    legend.title       = element_text(size = 15),
    legend.text        = element_text(size = 15),
    legend.position    = "top"
  )

p_combined

ggsave("combined_single_plot.png", p_combined,
       width = 7, height = 6, dpi = 300)
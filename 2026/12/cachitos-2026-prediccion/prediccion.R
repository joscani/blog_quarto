# Predicción de menciones en Nochevieja a Cachitos 2026, hecha ANTES de la emisión.
# Uso: Rscript prediccion.R   (desde esta carpeta)
library(tidyverse)
library(brms)
library(posterior, include.only = c("summarise_draws", "as_draws"))

raiz <- "~/proyecto_cachitos"
annos <- 2019:2025

# 1. Lectura de los textos del OCR ------------------------------------------
limpia <- function(x) {
  x |> stringi::stri_trans_general("Latin-ASCII") |> tolower() |>
    str_replace_all("[^a-z0-9]+", " ") |> str_trim()
}

rotulos <- tibble(anno = annos) |>
  mutate(fichero = map(anno, \(a) list.files(file.path(raiz, paste0(a, "_txt")), full.names = TRUE))) |>
  unnest(fichero) |>
  mutate(fotograma = str_extract(basename(fichero), "^[0-9]+"),
         texto = limpia(map_chr(fichero, read_file))) |>
  filter(nchar(texto) >= 25) |>
  arrange(anno, fotograma) |>
  group_by(anno) |>
  mutate(anterior = lag(texto, default = ""),
         parecido = 1 - mapply(adist, texto, anterior) / pmax(nchar(texto), nchar(anterior))) |>
  ungroup() |>
  filter(parecido < 0.7)          # quita el mismo rótulo en fotogramas seguidos

# 2. Menciones: regla fijada antes de la emisión -----------------------------
# Se cuenta un rótulo por persona. Se excluyen homónimos (Marta Sánchez, etc.).
reglas <- tribble(
  ~persona,              ~si,                                        ~no,
  "Sánchez",             "\\bsanchez\\b|\\bperro sanxe\\b",          "marta sanchez|alejandro sanchez|carlos baute",
  "Feijóo",              "\\bfeijoo\\b",                             "^$",
  "Ayuso",               "\\bayuso\\b",                              "^$",
  "Abascal",             "\\babascal\\b",                            "^$",
  "Trump",               "\\btrump",                                 "^$",
  "Emérito",             "\\be ?merito\\b|\\brey juan carlos\\b",    "master",
  "Puigdemont",          "\\bpuigdemont\\b",                         "^$",
  "Yolanda Díaz",        "\\byolanda diaz\\b",                       "^$",
  "Pablo Iglesias",      "\\bpablo iglesias\\b|iglesias y (errejon|montero)", "^$",
  "Almeida",             "\\balmeida\\b",                            "^$",
  "Ábalos/Koldo/Cerdán", "\\babalos\\b|\\bkoldo\\b|\\bcerdan\\b",    "^$",
  "Mazón",               "\\bmazon\\b",                              "^$",
  "Begoña Gómez",        "\\bbegona gomez\\b",                       "^$",
  "Milei",               "\\bmilei\\b",                              "^$"
)

detalle <- cross_join(rotulos, reglas) |>
  filter(str_detect(texto, si), !str_detect(texto, no)) |>
  select(anno, fotograma, persona, texto)

n_rotulos <- count(rotulos, anno, name = "n_rotulos")
menciones <- expand_grid(persona = reglas$persona, anno = annos) |>
  left_join(count(detalle, persona, anno), by = c("persona", "anno")) |>
  mutate(n = replace_na(n, 0L)) |>
  left_join(n_rotulos, by = "anno")

# 3. Modelo de Poisson multinivel --------------------------------------------
# Un solo modelo compilado; los dos ajustes van en paralelo (4 cadenas cada uno).
base <- brm(n ~ 1 + offset(log(n_rotulos / 600)) + (1 | persona) + (1 | anno) + (1 | persona:anno),
            data = menciones, family = poisson(), backend = "cmdstanr",
            prior = c(prior(normal(0, 1), class = Intercept),
                      prior(normal(0, 1), class = sd)),
            chains = 0)
ajustes <- parallel::mclapply(
  list(hasta_2024 = filter(menciones, anno <= 2024), hasta_2025 = menciones),
  \(d) update(base, newdata = d, recompile = FALSE, chains = 4, cores = 4,
              iter = 5000, warmup = 1500, seed = 2026,
              control = list(adapt_delta = 0.99), refresh = 0, silent = 2),
  mc.cores = 2)
m24 <- ajustes$hasta_2024
m25 <- ajustes$hasta_2025

predice <- function(modelo, anno_nuevo, n_rot) {
  nuevo <- tibble(persona = reglas$persona, anno = anno_nuevo, n_rotulos = n_rot)
  set.seed(1)
  yrep <- posterior_predict(modelo, newdata = nuevo, allow_new_levels = TRUE,
                            sample_new_levels = "gaussian")
  list(resumen = nuevo |>
         mutate(media = colMeans(yrep), q10 = apply(yrep, 2, quantile, 0.1),
                q90 = apply(yrep, 2, quantile, 0.9), prob_alguna = colMeans(yrep > 0)),
       yrep = yrep)
}

# 3a. Prueba con el pasado: ajusta hasta 2024 y predice 2025
p25 <- predice(m24, 2025, n_rotulos$n_rotulos[n_rotulos$anno == 2025])$resumen |>
  left_join(filter(menciones, anno == 2025) |> select(persona, n), by = "persona") |>
  mutate(dentro = n >= q10 & n <= q90)

# 3b. Predicción de 2026: mismos rótulos que en 2025 (el número real no se sabe)
p <- predice(m25, 2026, n_rotulos$n_rotulos[n_rotulos$anno == 2025])
claude <- read_csv("prediccion_claude.csv", show_col_types = FALSE)
p26 <- p$resumen |> left_join(claude, by = "persona") |> arrange(desc(media))

# 4. Comprobaciones ------------------------------------------------------------
diagnostico <- function(m) c(rhat = max(rhat(m), na.rm = TRUE),
                             ess_min = min(summarise_draws(as_draws(m), "ess_bulk")$ess_bulk, na.rm = TRUE),
                             diverg = sum(subset(nuts_params(m), Parameter == "divergent__")$Value))
dx <- rbind(hasta_2024 = diagnostico(m24), hasta_2025 = diagnostico(m25))
print(dx)
stopifnot(nrow(menciones) == 14 * 7, sum(menciones$n) == nrow(detalle),
          !anyNA(p26), nrow(p26) == 14, all(dx[, "rhat"] < 1.01),
          !anyDuplicated(detalle[c("anno", "fotograma", "persona")]))

write_csv(detalle, "menciones_detalle.csv")
write_csv(menciones, "menciones_2019_2025.csv")
write_csv(p26 |> select(persona, media, q10, q90, prob_alguna), "prediccion_modelo.csv")

g <- p26 |>
  mutate(persona = fct_reorder(persona, media)) |>
  ggplot(aes(y = persona)) +
  geom_linerange(aes(xmin = q10, xmax = q90, colour = "Modelo"), position = position_nudge(y = 0.15), linewidth = 1) +
  geom_point(aes(x = media, colour = "Modelo"), position = position_nudge(y = 0.15), size = 2.5) +
  geom_linerange(aes(xmin = claude_q10, xmax = claude_q90, colour = "Claude"), position = position_nudge(y = -0.15), linewidth = 1) +
  geom_point(aes(x = claude_media, colour = "Claude"), position = position_nudge(y = -0.15), size = 2.5) +
  scale_colour_manual(values = c(Modelo = "#1b6ca8", Claude = "#d1603d")) +
  scale_x_continuous(breaks = seq(0, 20, 2)) +
  labs(title = "Nochevieja a Cachitos 2026: predicción antes de la emisión",
       subtitle = "Rótulos que mencionan a cada persona. Media e intervalo del 80 %",
       x = "Número de rótulos", y = NULL, colour = NULL) +
  theme_minimal(base_size = 13) + theme(legend.position = "top")
ggsave("prediccion.png", g, width = 9, height = 6, dpi = 150, bg = "white")

options(width = 150)
print(n_rotulos)
print(menciones |> select(-n_rotulos) |> pivot_wider(names_from = anno, values_from = n), n = 20)
cat("\nPrueba: 2025 predicho con datos hasta 2024\n"); print(p25 |> select(persona, media, q10, q90, n, dentro), n = 20)
cat("Dentro del intervalo:", sum(p25$dentro), "de", nrow(p25), "\n")
cat("Error absoluto medio: modelo", mean(abs(p25$media - p25$n)), "\n")
cat("Error absoluto medio: repetir 2024", with(menciones, mean(abs(n[anno == 2024] - n[anno == 2025]))), "\n")
cat("\nPredicción 2026\n"); print(p26 |> select(persona, media, q10, q90, claude_media, claude_q10, claude_q90), n = 20)
sanchez <- which(reglas$persona == "Sánchez")
cat("P(Sánchez es el más mencionado, sin empate):", mean(p$yrep[, sanchez] > apply(p$yrep[, -sanchez], 1, max)), "\n")
print(summary(m25)$random)

# ¿Dónde se separa el modelo sin multinivel del MRP? Provincia a provincia
#
# Los dos modelos usan las mismas entrevistas, la misma tabla de
# postestratificación y la misma participación por celda. Lo que cambia:
#   Sin multinivel: efectos fijos, cada coeficiente solo con sus datos
#                   (25_modelo_sin_multinivel.R).
#   MRP:            efectos con partial pooling y algunos términos más.
#
# Distancia entre dos repartos de voto: índice de disimilitud
#   D = 1/2 * sum_k |p_k - q_k|  (en puntos de %)
#   = % del voto que habría que mover de unos partidos a otros para pasar de
#     un reparto al otro.
# Se mira junto al número de entrevistas de cada provincia (y tramo).
#
# Salida: completo/sin_m_vs_mrp_provincias.png
#
#   Rscript 2026/11/mrp-multiencuesta/completo/26_sin_m_vs_mrp_provincias.R   (~1 min)

library(tidyverse)

dir_completo <- here::here("2026/11/mrp-multiencuesta/completo/datos")

celdas <- readRDS(file.path(dir_completo, "tabla_post.rds")) |>
  mutate(tramo = case_when(edad %in% c("18-20", "21-24", "25-34") ~ "18-34",
                           edad == "65+" ~ "65+",
                           .default = "35-64"))
posterior <- readRDS(file.path(dir_completo, "posterior_celdas_80.rds"))
pred_sin_m <- readRDS(file.path(dir_completo, "pred_sin_m.rds"))
encuestas <- readRDS(file.path(dir_completo, "encuestas_completo.rds"))
partidos <- setdiff(names(posterior), c("draw", "celda", "part"))

# ---- % de voto por grupo con cada modelo ---------------------------------------

mrp_por <- function(por) {
  posterior |>
    inner_join(select(celdas, celda, N, all_of(por)), by = "celda") |>
    summarise(across(all_of(partidos), ~ sum(N * part * .x)), .by = all_of(c("draw", por))) |>
    pivot_longer(all_of(partidos), names_to = "partido", values_to = "votos") |>
    mutate(pct = 100 * votos / sum(votos), .by = all_of(c("draw", por))) |>
    summarise(mrp = mean(pct), .by = all_of(c(por, "partido")))
}

sin_m_por <- function(por) {
  pred_sin_m |>
    inner_join(select(celdas, celda, N, all_of(por)), by = "celda") |>
    summarise(votos = sum(N * part * p), .by = all_of(c(por, "partido"))) |>
    mutate(sin_m = 100 * votos / sum(votos), .by = all_of(por)) |>
    select(-votos)
}

# Entrevistas que usan los dos modelos (las del modelo sin multinivel: con
# partido, provincia, estudios y recuerdo)
n_por <- function(por) {
  encuestas |>
    filter(!is.na(voto_sim), !is.na(prov), !is.na(edu), !is.na(rec)) |>
    mutate(cod = prov,
           tramo = case_when(edad %in% c("18-20", "21-24", "25-34") ~ "18-34",
                             edad == "65+" ~ "65+",
                             .default = "35-64")) |>
    count(across(all_of(por)))
}

compara <- function(por) {
  mrp_por(por) |>
    inner_join(sin_m_por(por), by = c(por, "partido"))
}

# ---- Provincias, total -----------------------------------------------------------

prov <- compara("cod")

# comprobación: 52 provincias x 15 partidos, y cada reparto suma 100
stopifnot(nrow(prov) == 52 * length(partidos),
          prov |> summarise(a = sum(mrp), b = sum(sin_m), .by = cod) |>
            with(all(abs(a - 100) < 1e-6 & abs(b - 100) < 1e-6)))

dist_prov <- prov |>
  summarise(D = sum(abs(sin_m - mrp)) / 2,
            # el partido con más diferencia, con signo (sin M - MRP)
            partido = partido[which.max(abs(sin_m - mrp))],
            dif = (sin_m - mrp)[which.max(abs(sin_m - mrp))],
            .by = cod) |>
  left_join(n_por("cod"), by = "cod") |>
  left_join(distinct(celdas, cod, provincia), by = "cod") |>
  arrange(desc(D))

dist_prov |>
  mutate(across(c(D, dif), \(x) round(x, 1))) |>
  select(provincia, n, D, partido, dif) |>
  print(n = Inf)

# ¿Se separan más donde hay menos entrevistas?
cor(log(dist_prov$n), dist_prov$D, method = "spearman")

# ---- Provincia x tramo -------------------------------------------------------------

dist_tramo <- compara(c("cod", "tramo")) |>
  summarise(D = sum(abs(sin_m - mrp)) / 2,
            partido = partido[which.max(abs(sin_m - mrp))],
            dif = (sin_m - mrp)[which.max(abs(sin_m - mrp))],
            .by = c(cod, tramo)) |>
  left_join(n_por(c("cod", "tramo")), by = c("cod", "tramo")) |>
  left_join(distinct(celdas, cod, provincia), by = "cod") |>
  arrange(desc(D))

stopifnot(nrow(dist_tramo) == 52 * 3)

dist_tramo |>
  slice_head(n = 15) |>
  mutate(across(c(D, dif), \(x) round(x, 1))) |>
  select(provincia, tramo, n, D, partido, dif) |>
  print(n = Inf)

# Resumen por tamaño de muestra
dist_tramo |>
  mutate(n_grupo = cut(n, c(0, 20, 50, 100, 200, Inf), right = FALSE,
                       labels = c("menos de 20", "20-49", "50-99", "100-199", "200 o más"))) |>
  summarise(grupos = n(), D_mediana = median(D), D_max = max(D), .by = n_grupo) |>
  arrange(n_grupo) |>
  mutate(across(starts_with("D"), \(x) round(x, 1)))

# ---- Gráfico -----------------------------------------------------------------------

etiquetas <- dist_tramo |> slice_max(D, n = 8)

g <- ggplot(dist_tramo, aes(n, D, colour = tramo)) +
  geom_point(size = 2, alpha = 0.7) +
  ggrepel::geom_text_repel(data = etiquetas,
                           aes(label = paste0(provincia, " ", tramo, "\n", partido, " ", sprintf("%+.0f", dif))),
                           size = 3, lineheight = 0.9, show.legend = FALSE, min.segment.length = 0) +
  scale_x_log10() +
  scale_colour_manual(values = c("18-34" = "#D95F02", "35-64" = "#1B9E77", "65+" = "#7570B3")) +
  labs(x = "Entrevistas en la provincia y tramo (escala log)",
       y = "Distancia entre los dos repartos (puntos)",
       colour = NULL,
       title = "¿Dónde se separa el modelo sin multinivel del MRP?",
       subtitle = "Cada punto, una provincia y un tramo de edad. Distancia: % del voto que habría que mover para pasar de un reparto al otro.\nEtiqueta: el partido con más diferencia (sin multinivel − MRP).",
       caption = "Mismas entrevistas, misma tabla de postestratificación y misma participación por celda. Octubre de 2026, casa media.") +
  theme_minimal(base_size = 12) +
  theme(panel.grid.minor = element_blank(),
        plot.title = element_text(face = "bold"),
        plot.title.position = "plot",
        plot.subtitle = element_text(size = 9, colour = "grey30"),
        plot.caption = element_text(colour = "grey50", hjust = 0, size = 8),
        legend.position = "top")

ggsave(here::here("2026/11/mrp-multiencuesta/completo/sin_m_vs_mrp_provincias.png"), g,
       width = 10, height = 6.5, dpi = 200, bg = "white")

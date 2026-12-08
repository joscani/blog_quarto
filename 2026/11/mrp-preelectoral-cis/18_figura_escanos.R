# Histogramas de escaños del MRP con el 3584 (participación 70,4 %), con el estilo de
# fig-escanos-resto de 2026/10/full-bayesian/seguimiento.qmd: una fila por partido, barra =
# frecuencia de cada número de escaños en las 1.000 simulaciones (cada fila a su escala),
# línea blanca (en los grandes, triángulo) = media, discontinua = 23-J. Cifra: media redondeada por mayores restos.
# Mismos partidos y mismo orden en las tres versiones.
#   Rscript 2026/11/mrp-preelectoral-cis/18_figura_escanos.R
# Salidas: escanos_3584_<version>_{grandes,resto}.png
pdf(NULL)
suppressMessages({library(dplyr); library(tidyr); library(ggplot2)})
dir_p <- "2026/11/mrp-preelectoral-cis"
fich <- c(sin_ideol = "3584_nuts", ideol = "3584_ideol_nuts", ideol_bloques = "3584_ideol_nuts_rl")
rot <- c(sin_ideol = "sin ideología", ideol = "con ideología", ideol_bloques = "con ideología y recuerdo por bloques")

# colores y 23-J del seguimiento; PP con UPN (138); Frente Amplio sin línea (Sumar con Podemos: 31, fuera de escala)
etq <- c(PP = "PP", PSOE = "PSOE", VOX = "Vox", FA = "Frente Amplio", ERC = "ERC", BILDU = "EH Bildu", JUNTS = "Junts",
         PNV = "PNV", COMPROMIS = "Compromís", AA = "Adelante Andalucía", BNG = "BNG", ARA_MES = "Ara Més-FA",
         UPC = "UPC", PODEMOS = "Podemos", CCA = "CC")
col <- c(PP = "#005999", PSOE = "#FF0126", Vox = "#51962A", "Frente Amplio" = "#A00B85", ERC = "#F5A21D", "EH Bildu" = "#00A56D",
         Junts = "#00C2B4", PNV = "#008141", "Compromís" = "#E0731D", "Adelante Andalucía" = "#8C66F1", BNG = "#7F9CC4",
         "Ara Més-FA" = "#7A9A01", UPC = "#8B5A2B", Podemos = "#6F2C91", CC = "#D44A20")
ref_23j <- c(PP = 138, PSOE = 121, Vox = 33, ERC = 7, Junts = 7, "EH Bildu" = 6, PNV = 5, BNG = 1, CC = 1)

# media redondeada por mayores restos (suma 350)
mayores_restos <- function(m) {
  b <- floor(m)
  falta <- 350 - sum(b)
  b + (rank(-(m - b), ties.method = "first") <= falta)
}
lee <- function(v) {
  p <- readRDS(file.path(dir_p, "datos", paste0("postestrat_", fich[[v]], ".rds")))
  e <- which(abs(p$escenarios - 0.704) < 1e-9)
  tot <- apply(p$escanos[[e]], 2:3, sum)
  res <- readr::read_csv(file.path(dir_p, "datos", paste0("escanos_", fich[[v]], ".csv")), show_col_types = FALSE) |>
    filter(participacion == 0.704)
  stopifnot(length(e) == 1, nrow(tot) == 1000, all(rowSums(tot) == 350),
            all(apply(tot, 2, median)[res$partido] == res$esc_mediana)) # misma fuente que la tabla
  fuera <- setdiff(colnames(tot), names(etq))
  stopifnot(all(tot[, fuera] == 0)) # lo no dibujado no tiene escaños
  tot
}
tots <- lapply(setNames(names(fich), names(fich)), lee)
resumen <- bind_rows(lapply(names(tots), function(v) {
  m <- colMeans(tots[[v]])
  tibble(version = v, k = names(m), media = m, etiqueta = mayores_restos(m),
         lo90 = apply(tots[[v]], 2, quantile, 0.05), hi90 = apply(tots[[v]], 2, quantile, 0.95)) |>
    filter(k %in% names(etq)) |> mutate(partido = etq[k])
}))
stopifnot(all(tapply(resumen$etiqueta, resumen$version, sum) == 350))
grandes <- etq[c("PP", "PSOE", "VOX")]
con <- unique(resumen$partido[resumen$hi90 > 0 & !resumen$partido %in% grandes])
niv <- list( # de abajo arriba; mismo orden en las tres versiones (por la media global)
  grandes = rev(unname(grandes)),
  resto = resumen |> filter(partido %in% con) |> summarise(m = mean(media), .by = partido) |> arrange(m) |> pull(partido)
)

dibuja <- function(v, cual) {
  ps <- niv[[cual]]
  fila <- setNames(seq_along(ps), ps)
  d <- as_tibble(tots[[v]]) |> pivot_longer(everything(), names_to = "k", values_to = "escanos") |>
    mutate(partido = etq[k]) |> filter(partido %in% ps)
  barras <- d |> count(partido, escanos) |> mutate(alto = 0.85 * n / max(n), .by = partido) |> mutate(y = fila[partido])
  r <- resumen |> filter(version == v, partido %in% ps) |>
    mutate(y = fila[partido], texto = sprintf("%d  (%d – %d)", as.integer(etiqueta), round(lo90), round(hi90)))
  ref <- tibble(partido = names(ref_23j), escanos = ref_23j) |> filter(partido %in% ps) |> mutate(y = fila[partido])
  xmax <- max(barras$escanos, ref$escanos)
  gr <- cual == "grandes"
  x_texto <- xmax + if (gr) 4 else 1.2
  media <- if (gr) geom_point(data = r, aes(x = media, y = y - 0.06), shape = 17, size = 2, colour = "grey10") else
    geom_segment(data = r, aes(x = media, xend = media, y = y, yend = y + 0.85), colour = "white", linewidth = 0.9)
  ggplot() +
    geom_rect(data = barras, aes(xmin = escanos - 0.48, xmax = escanos + 0.48, ymin = y, ymax = y + alto, fill = partido), alpha = 0.85) +
    media +
    geom_segment(data = ref, aes(x = escanos, xend = escanos, y = y, yend = y + 0.92), colour = "grey20", linewidth = 0.5, linetype = "dashed") +
    geom_text(data = r, aes(x = x_texto, y = y + 0.35, label = texto), hjust = 0, size = 3.6, fontface = "bold", colour = "grey25") +
    annotate("text", x = x_texto, y = length(ps) + 1.05, label = "media (IC 90 %)", hjust = 0, size = 3.2, colour = "grey45") +
    scale_fill_manual(values = col, guide = "none") +
    scale_y_continuous(breaks = fila + 0.35, labels = names(fila), expand = expansion(mult = c(0.03, 0.03))) +
    scale_x_continuous(breaks = if (gr) seq(40, 140, 20) else seq(0, xmax, 2), minor_breaks = NULL,
                       limits = if (gr) c(31, x_texto + 22) else c(-0.6, x_texto + 3.4), expand = expansion(mult = 0.01)) +
    labs(x = "Escaños", y = NULL,
         title = paste0("Escaños del 29-N: MRP con el preelectoral del CIS, ", rot[[v]]),
         subtitle = paste0("Barra: frecuencia de cada número de escaños en 1.000 simulaciones (cada fila a su escala).\n",
                           if (gr) "Triángulo: media. Discontinua: 23-J (PP con UPN)." else
                             "Línea blanca: media. Discontinua: 23-J. Frente Amplio: Sumar con Podemos tuvo 31, fuera de escala."),
         caption = paste0("CIS 3584, 7-30 de octubre de 2026. Participación del 70,4 %.\n",
                          "Solo error muestral del modelo de voto: la incertidumbre real es mayor. muestrear-no-es-pecado.es")) +
    theme_minimal(base_size = 12) +
    theme(panel.grid.major.y = element_blank(), panel.grid.minor.y = element_blank(),
          plot.title = element_text(face = "bold"), plot.title.position = "plot", plot.caption.position = "plot",
          plot.subtitle = element_text(colour = "grey30", size = 9.5), plot.caption = element_text(colour = "grey45", size = 8, hjust = 0),
          plot.background = element_rect(fill = "white", colour = NA))
}
guarda <- function(v, cual) {
  f <- file.path(dir_p, paste0("escanos_3584_", v, "_", cual, ".png"))
  ggsave(f, dibuja(v, cual), width = 8.88, height = if (cual == "grandes") 4.6 else 6.8, dpi = 300, bg = "white")
  cat("guardado:", f, "\n")
}
combi <- expand_grid(v = names(fich), cual = c("grandes", "resto"))
invisible(Map(guarda, combi$v, combi$cual))
cat("\nmedia redondeada por mayores restos (suma 350)\n")
print(resumen |> select(version, partido, etiqueta) |> pivot_wider(names_from = version, values_from = etiqueta), n = 20)

# Voto estimado por edad en España (MRP multiencuesta): una línea por partido,
# como el gráfico de El País («Cómo ha votado cada edad», 29-N).
#
# Tramos: 18-24 (18-20 + 21-24), 25-34, 35-44, 45-54, 55-64 y 65+. La tabla de
# postestratificación no tiene decenios (18-29, 30-39, ...): no se pueden
# reproducir los tramos de El País.
#
# % de voto = votos del partido / votos a candidatura + blanco, con
# votos = N * part * p (N de la tabla, part y p de cada draw). UPN va con el PP.
# Punto = media de los 1.000 draws; el CSV lleva también el intervalo del 90 %.
#
# Entradas: completo/datos/tabla_post<suf>.rds, posterior_celdas_<PART><suf>.rds
# Salidas:  completo/voto_por_edad_<PART><suf>.png y datos/voto_por_edad_<PART><suf>.csv
#
#   Rscript 2026/11/mrp-multiencuesta/completo/52_voto_por_edad.R   (~1 min)
#   (por defecto VARIANTE=semilla_mn_lr_c24 FUENTE=numpyro PART=70)

pdf(NULL) # que no escriba Rplots.pdf en la raíz del repo
library(tidyverse)

variante <- Sys.getenv("VARIANTE", "semilla_mn_lr_c24")
fuente <- Sys.getenv("FUENTE", "numpyro")
part_cod <- Sys.getenv("PART", "70")
stopifnot(part_cod %in% c("70", "80"), fuente %in% c("stan", "numpyro"))
suf <- paste0(if (variante == "") "" else paste0("_", variante),
              if (fuente == "numpyro") "_numpyro" else "")
part_txt <- c("70" = "70,4 % (la del 23-J)", "80" = "80 %")[[part_cod]]

dir_completo <- here::here("2026/11/mrp-multiencuesta/completo/datos")
dir_salida <- here::here("2026/11/mrp-multiencuesta/completo")

tramos <- c("18-24", "25-34", "35-44", "45-54", "55-64", "65+")
celdas <- readRDS(file.path(dir_completo, paste0("tabla_post", suf, ".rds"))) |>
  mutate(tramo = factor(if_else(edad %in% c("18-20", "21-24"), "18-24", as.character(edad)),
                        tramos))
stopifnot(!anyNA(celdas$tramo))
posterior <- readRDS(file.path(dir_completo, paste0("posterior_celdas_", part_cod, suf, ".rds")))
partidos <- setdiff(names(posterior), c("draw", "celda", "part"))
stopifnot(nrow(posterior) == 1000 * nrow(celdas), setequal(posterior$celda, celdas$celda))

# ---- Votos por draw y tramo -----------------------------------------------------

voto <- posterior |>
  inner_join(select(celdas, celda, N, tramo), by = "celda") |>
  summarise(across(all_of(partidos), ~ sum(N * part * .x)), .by = c(draw, tramo)) |>
  pivot_longer(all_of(partidos), names_to = "partido", values_to = "votos") |>
  mutate(partido = if_else(partido == "UPN", "PP", partido)) |>
  summarise(votos = sum(votos), .by = c(draw, tramo, partido)) |>
  mutate(pct = 100 * votos / sum(votos), .by = c(draw, tramo))

stopifnot(all(abs(summarise(voto, s = sum(pct), .by = c(draw, tramo))$s - 100) < 1e-9),
          nrow(voto) == 1000 * length(tramos) * (length(partidos) - 1),
          !anyNA(voto$pct))

# Recálculo independiente (base R, matrices): % del PP y de VOX en el draw 1
d1 <- merge(posterior[posterior$draw == 1, ], celdas[, c("celda", "N", "tramo")], by = "celda")
w <- d1$N * d1$part
m <- rowsum(as.matrix(d1[, partidos]) * w, d1$tramo)
m[, "PP"] <- m[, "PP"] + m[, "UPN"]
m <- 100 * m[, setdiff(partidos, "UPN")] / rowSums(m[, setdiff(partidos, "UPN")])
chk <- voto |> filter(draw == 1, partido %in% c("PP", "VOX")) |>
  mutate(ref = m[cbind(as.character(tramo), partido)])
stopifnot(all(abs(chk$pct - chk$ref) < 1e-9))

resumen <- voto |>
  summarise(media = mean(pct), q05 = quantile(pct, 0.05), q95 = quantile(pct, 0.95),
            .by = c(tramo, partido)) |>
  arrange(tramo, desc(media))
write_csv(resumen, file.path(dir_completo, paste0("voto_por_edad_", part_cod, suf, ".csv")))

# ---- Gráfico ----------------------------------------------------------------------

colores <- c(PP = "#1D5FA8", PSOE = "#E03A2B", VOX = "#6CBF45",
             SUMAR = "#E0607E", PODEMOS = "#6B2E68")
nombres <- c(PP = "PP", PSOE = "PSOE", VOX = "Vox", SUMAR = "Sumar", PODEMOS = "Podemos")
graf <- resumen |>
  filter(partido %in% names(colores)) |>
  mutate(partido = factor(partido, names(colores)), x = as.integer(tramo),
         etiqueta = format(round(media), trim = TRUE))
stopifnot(nrow(graf) == length(tramos) * length(colores))

# Etiquetas encima o debajo del punto según quede por encima o debajo del
# partido más cercano en ese tramo (evita que se pisen)
vecino <- function(v) { # valor del partido más cercano en el mismo tramo
  d <- abs(outer(v, v, "-"))
  diag(d) <- Inf
  v[apply(d, 1, which.min)]
}
graf <- graf |>
  mutate(vjust = if_else(media > vecino(media), -0.9, 1.9), .by = tramo)
final <- filter(graf, x == length(tramos)) |>
  mutate(texto = paste0(nombres[as.character(partido)], " ", etiqueta, "%"))

g <- ggplot(graf, aes(x, media, colour = partido)) +
  geom_ribbon(aes(ymin = q05, ymax = q95, fill = partido), alpha = 0.18, colour = NA) +
  geom_line(linewidth = 1.4) +
  geom_point(size = 3.6, stroke = 1.2, shape = 21, fill = NA) +
  geom_point(aes(fill = partido), size = 3.6, shape = 21, colour = "white", stroke = 1.2) +
  geom_text(data = filter(graf, x < length(tramos)),
            aes(label = etiqueta, vjust = vjust), fontface = "bold", size = 4.2,
            show.legend = FALSE) +
  ggrepel::geom_text_repel(data = final, aes(label = texto), hjust = 0, direction = "y",
                           nudge_x = 0.15, xlim = c(length(tramos) + 0.1, NA),
                           segment.colour = NA, fontface = "bold", size = 4.6,
                           show.legend = FALSE) +
  scale_colour_manual(values = colores, guide = "none") +
  scale_fill_manual(values = colores, guide = "none") +
  scale_x_continuous(breaks = seq_along(tramos), labels = tramos,
                     expand = expansion(add = c(0.3, 1.4))) +
  scale_y_continuous(labels = \(y) if_else(y == max(y, na.rm = TRUE), paste0(y, "%"), as.character(y)),
                     limits = c(0, NA), expand = expansion(mult = c(0, 0.08))) +
  coord_cartesian(clip = "off") +
  labs(x = NULL, y = NULL,
       title = "Cómo votaría cada edad",
       subtitle = paste0("Voto estimado por edad, en % sobre votos a candidatura y en blanco.\n",
                         "Si votase el ", part_txt, ". Banda: intervalo de credibilidad del 90 %."),
       caption = paste0("MRP con encuestas del CIS, 40dB, More in Common y Ateneo del Dato.\n",
                        "Punto: media de 1.000 simulaciones de la posterior; banda: percentiles 5 y 95.\n",
                        "UPN, con el PP. muestrear-no-es-pecado.es")) +
  theme_minimal(base_size = 14) +
  theme(plot.title = element_text(face = "bold", size = 20),
        plot.subtitle = element_text(colour = "grey35"),
        plot.caption = element_text(colour = "grey45", hjust = 0, size = 9),
        plot.title.position = "plot", plot.caption.position = "plot",
        panel.grid.minor = element_blank(),
        panel.grid.major.x = element_line(colour = "grey85"),
        axis.line.x = element_line(colour = "grey20"),
        axis.text = element_text(size = 12),
        plot.margin = margin(15, 15, 10, 15))

salida <- file.path(dir_salida, paste0("voto_por_edad_", part_cod, suf, ".png"))
ggsave(salida, g, width = 8, height = 6.2, dpi = 200, bg = "white")

cat("\n% de voto por tramo (media de los draws):\n")
print(resumen |> filter(partido %in% names(colores)) |>
        select(partido, tramo, media) |> mutate(media = round(media, 1)) |>
        pivot_wider(names_from = tramo, values_from = media))
cat("\nGuardado:", salida, "\n")

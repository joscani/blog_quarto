# Ejemplo numérico (Granada) y figura del voto por edad antes y después del ajuste.
#
# Ejemplo: MRP multiencuesta (post V), media de los draws por celda, provincia de
# Granada, agrupado en dos grupos de edad (18-34 y 35 o más) y cuatro partidos
# (PP, PSOE, VOX y Resto). Participación homogénea. Se ajusta la tabla 2 x 4 con
# IPF a los votos reales de Granada y se comprueba que la razón de razones
# PP/VOX entre grupos no cambia. Es una ilustración: el ajuste del post se hace
# celda a celda y draw a draw (02_ajuste.R).
#
# Salidas:
#   datos/ejemplo_granada.rds        tablas del ejemplo (personas, votos, %)
#   datos/ejemplo_celdas_granada.rds seis celdas de la tabla de postestratificación
#                                    de Granada, antes y después del ajuste
#   fig_voto_edad.png                PP, PSOE, VOX y FRENTES por edad, antes y después
#
#   Rscript 2026/12/ajuste-voto-real/03_ejemplo_figuras.R

library(dplyr)
library(tidyr)
library(ggplot2)

dir_post <- here::here("2026/12/ajuste-voto-real")
dir_datos <- file.path(dir_post, "datos")
source(file.path(dir_post, "00_categorias.R"))

# ---- ejemplo de Granada ---------------------------------------------------------------
dm <- here::here("2026/11/mrp-multiencuesta/completo/datos")
tab <- readRDS(file.path(dm, "tabla_post_semilla_mn_lr_c24_numpyro.rds")) |>
  filter(provincia == "Granada")
post <- readRDS(file.path(
  dm,
  "posterior_celdas_70_semilla_mn_lr_c24_numpyro.rds"
)) |>
  filter(celda %in% tab$celda) |>
  inner_join(
    tab |> select(celda, cod, provincia, ccaa, N, sexo, edad, edu, rec),
    by = "celda"
  ) |>
  a_29n_multi()
p_celda <- post |>
  summarise(across(all_of(cats_multi), mean), .by = c(celda, N, edad))

votos <- readRDS(file.path(dir_datos, "votos_29n_prov.rds")) |>
  filter(provincia == "Granada")
res <- readRDS(file.path(dir_datos, "resumen_29n_prov.rds")) |>
  filter(provincia == "Granada")
partidos_ej <- c("PP", "PSOE", "VOX")
a_ej <- function(x) if_else(x %in% partidos_ej, x, "Resto")

# votantes por grupo con participación homogénea: N del grupo * válidos / N de Granada
grupo <- function(edad) {
  if_else(edad %in% c("18-20", "21-24", "25-34"), "18-34", "35 o más")
}
semilla <- p_celda |>
  mutate(grupo = grupo(as.character(edad)), n = N * res$validos / sum(N)) |>
  pivot_longer(all_of(cats_multi), names_to = "partido", values_to = "p") |>
  mutate(partido = a_ej(partido)) |>
  summarise(votos = sum(n * p), .by = c(grupo, partido))
objetivo <- votos |>
  mutate(partido = a_ej(categoria)) |>
  summarise(votos = sum(votos), .by = partido)

M0 <- xtabs(votos ~ grupo + partido, semilla)[, c(partidos_ej, "Resto")]
filas <- rowSums(M0)
cols <- objetivo$votos[match(colnames(M0), objetivo$partido)]
names(cols) <- colnames(M0)

# IPF clásico: alterna columnas (votos reales) y filas (votantes de cada grupo)
M <- M0
for (it in 1:1000) {
  M <- sweep(M, 2, cols / colSums(M), "*")
  M <- sweep(M, 1, filas / rowSums(M), "*")
  if (max(abs(colSums(M) / cols - 1)) < 1e-10) break
}
razon <- function(M) M[, "PP"] / M[, "VOX"]
stopifnot(
  max(abs(colSums(M) / cols - 1)) < 1e-10,
  max(abs(rowSums(M) / filas - 1)) < 1e-10,
  abs(razon(M)[2] / razon(M)[1] - razon(M0)[2] / razon(M0)[1]) < 1e-8 # se conserva la razón de razones
)
pct <- function(M) 100 * M / rowSums(M)
ejemplo <- list(
  semilla = M0,
  ajustada = M,
  filas = filas,
  objetivo = cols,
  pct_semilla = pct(M0),
  pct_ajustada = pct(M),
  pct_total_semilla = 100 * colSums(M0) / sum(M0),
  pct_total_real = 100 * cols / sum(cols),
  razon_semilla = razon(M0),
  razon_ajustada = razon(M),
  iteraciones = it
)
saveRDS(ejemplo, file.path(dir_datos, "ejemplo_granada.rds"))
print(lapply(
  ejemplo[c(
    "pct_semilla",
    "pct_ajustada",
    "pct_total_semilla",
    "pct_total_real",
    "razon_semilla",
    "razon_ajustada"
  )],
  round,
  2
))

# ---- ejemplo: celdas de la tabla de postestratificación (Granada) ----------------------
# Seis celdas de Granada del multiencuesta (de 252): la tabla del ejemplo de arriba sin
# agregar, celda a celda (sexo x edad x estudios x recuerdo) y draw a draw. Para cada
# draw, un delta por partido (mascara_real + IPF como en 02_ajuste.R, participación
# homogénea); las tablas guardadas son la media de los draws ajustados.
d_sel <- round(seq(1, max(post$draw), length.out = 200))
post200 <- filter(post, draw %in% d_sel)
Dg <- length(d_sel)
Cg <- nrow(tab)
Kg <- length(cats_multi)
cel_g <- tab$celda
Pm <- mascara_real(as.matrix(post200[, cats_multi]), post200$cod, votos)
Ag <- array(0, c(Dg, Cg, Kg), dimnames = list(NULL, NULL, cats_multi))
Ag[cbind(
  rep(match(post200$draw, d_sel), each = Kg),
  rep(match(post200$celda, cel_g), each = Kg),
  rep(seq_len(Kg), times = nrow(post200))
)] <- as.vector(t(Pm))
ng <- tab$N[match(cel_g, tab$celda)] * res$validos / sum(tab$N)
Vg <- votos |>
  mutate(categoria = if_else(categoria %in% cats_multi, categoria, "OTROS")) |>
  summarise(votos = sum(votos), .by = categoria)
Vg <- Vg$votos[match(cats_multi, Vg$categoria)]
Vg[is.na(Vg)] <- 0
act_g <- which(Vg > 0)
A2g <- Ag[,, act_g]
K2g <- length(act_g)
delta_g <- matrix(0, Dg, K2g)
for (it_g in 1:2000) {
  Qg <- A2g
  for (k in seq_len(K2g)) {
    Qg[,, k] <- A2g[,, k] * exp(delta_g[, k])
  }
  s <- rowSums(Qg, dims = 2)
  Qg <- Qg / rep(s, times = K2g)
  mv <- sapply(seq_len(K2g), function(k) as.vector(Qg[,, k] %*% ng))
  err <- max(abs(mv / matrix(Vg[act_g], Dg, K2g, byrow = TRUE) - 1))
  if (err < 1e-9) {
    break
  }
  delta_g <- delta_g + sweep(-log(mv), 2, log(Vg[act_g]), `+`)
}
stopifnot(err < 1e-9)

# comprobación: los delta medios coinciden con los del ajuste completo (200 draws)
delta_ref <- readRDS(file.path(
  dir_datos,
  "ajuste_delta_multi_homogenea.rds"
)) |>
  filter(cod == 18) |>
  filter(partido %in% cats_multi[act_g])
stopifnot(max(abs(colMeans(delta_g) - delta_ref$delta)) < 1e-3)

# % de cada partido en cada celda: media de los draws, antes y después del ajuste
part_ej <- c("PP", "PSOE", "VOX")
pct_celdas <- function(m) {
  p <- 100 * m[, part_ej, drop = FALSE]
  cbind(p, Resto = 100 - rowSums(p))
}
antes_g <- pct_celdas(apply(A2g, c(2, 3), mean))
despues_g <- pct_celdas(apply(Qg, c(2, 3), mean))

info_g <- tab[match(cel_g, tab$celda), ]
ej_celdas <- list(
  c("Hombres", "25-34", "media", "VOX"),
  c("Mujeres", "25-34", "media", "PP"),
  c("Hombres", "65+", "media", "PP"),
  c("Hombres", "65+", "media", "PSOE"),
  c("Hombres", "65+", "media", "VOX"),
  c("Mujeres", "65+", "media", "PP")
)
idx_ej <- sapply(ej_celdas, function(x) {
  w <- which(
    info_g$sexo == x[1] &
      info_g$edad == x[2] &
      info_g$edu == x[3] &
      info_g$rec == x[4]
  )
  stopifnot(length(w) == 1)
  w
})
celdas_ej <- info_g[idx_ej, c("sexo", "edad", "edu", "rec", "N")] |>
  mutate(votantes = ng[idx_ej])
celdas_sal <- celdas_ej[rep(seq_len(6), each = 4, times = 2), ] |>
  mutate(
    momento = rep(c("antes", "despues"), each = 6 * 4),
    partido = rep(rep(c(part_ej, "Resto"), times = 6), times = 2),
    pct = c(as.vector(t(antes_g[idx_ej, ])), as.vector(t(despues_g[idx_ej, ])))
  )
ejemplo_celdas <- list(
  celdas = celdas_sal,
  delta = setNames(colMeans(delta_g), cats_multi[act_g]),
  n_celdas = Cg
)
saveRDS(ejemplo_celdas, file.path(dir_datos, "ejemplo_celdas_granada.rds"))
print(as.data.frame(
  ejemplo_celdas$celdas |>
    filter(momento == "despues") |>
    pivot_wider(names_from = partido, values_from = pct) |>
    mutate(across(where(is.numeric), ~ round(.x, 1)))
))

grupos <- readRDS(file.path(dir_datos, "ajuste_grupos.rds"))
niveles_edad <- c("18-20", "21-24", "25-34", "35-44", "45-54", "55-64", "65+")
d <- grupos |>
  filter(
    variable == "edad",
    participacion == "homogenea",
    partido %in% c("PP", "PSOE", "VOX", "FRENTES")
  ) |>
  mutate(
    edad = factor(nivel, niveles_edad),
    partido = factor(
      partido,
      c("PP", "PSOE", "VOX", "FRENTES"),
      c("PP", "PSOE", "VOX", "Frentes")
    ),
    modelo = factor(modelo, c("cis", "multi"), c("CIS 3584", "Multiencuesta")),
    momento = factor(
      momento,
      c("antes", "despues"),
      c("Antes del ajuste", "Ajustado al 29-N")
    ),
    across(c(media, p05, p95), ~ 100 * .x)
  )
stopifnot(nrow(d) == 2 * 2 * 4 * 7, !anyNA(d))

colores <- c("CIS 3584" = "#257de0", "Multiencuesta" = "#f47230")
g <- ggplot(
  d,
  aes(edad, media, colour = modelo, group = interaction(modelo, momento))
) +
  geom_ribbon(
    data = filter(d, momento == "Ajustado al 29-N"),
    aes(ymin = p05, ymax = p95, fill = modelo),
    colour = NA,
    alpha = 0.18
  ) +
  geom_line(aes(linetype = momento), linewidth = 0.7) +
  geom_point(data = filter(d, momento == "Ajustado al 29-N"), size = 1.6) +
  facet_wrap(~partido, nrow = 1) +
  scale_colour_manual(values = colores, name = NULL) +
  scale_fill_manual(values = colores, guide = "none") +
  scale_linetype_manual(
    values = c("Antes del ajuste" = "22", "Ajustado al 29-N" = "solid"),
    name = NULL
  ) +
  scale_y_continuous(labels = \(x) paste0(x, " %")) +
  labs(
    x = "Edad",
    y = "Voto (% del voto válido)",
    title = "Voto por edad antes y después de ajustar al resultado del 29-N",
    subtitle = "Línea discontinua: estimación de cada MRP. Continua: ajustada a los votos reales de cada provincia (banda: 90 % de los draws).",
    caption = "Participación igual en todas las edades dentro de cada provincia. Votos: recuento provisional sin CERA (votomunicipal.es)."
  ) +
  theme_minimal(base_size = 11) +
  theme(
    legend.position = "top",
    panel.grid.minor = element_blank(),
    panel.grid.major.x = element_blank(),
    axis.text.x = element_text(angle = 45, hjust = 1),
    plot.title.position = "plot"
  )
ggsave(
  file.path(dir_post, "fig_voto_edad.png"),
  g,
  width = 10,
  height = 4.6,
  dpi = 200,
  bg = "white"
)
cat("guardados datos/ejemplo_granada.rds y fig_voto_edad.png\n")

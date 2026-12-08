# Postestratificación por celda y escaños del Congreso con el posterior del
# tracking del Día 10. Adaptado de 07_post_celdas.R (rama stan, sin efectos de
# casa: mrp_cis.stan) y 08_escanos.R. Escaños D'Hondt por provincia con el mapa
# del 29-N y umbral legal del 3 % provincial; OTROS no compite.
#
# Salidas (en track10/datos/ y track10/):
#   post_celdas_track10.rds           p (draws x celda x partido), pv, metadatos
#   escanos_track10_resumen.csv       mediana, media e IC90 por partido
#   escanos_track10_mayorias.csv      P(mayorías)
#   escanos_track10_provincias.csv    voto y escaños por provincia y partido
#   escanos_track10.png               distribución posterior de escaños
#
#   Rscript 2026/11/mrp-multiencuesta/track10/05_post_escanos_track.R

library(dplyr)
library(tidyr)
library(readr)
library(ggplot2)
library(ggdist)
library(cmdstanr)

modo <- "nuts"

dir_proy <- here::here("2026/11/mrp-multiencuesta")
dir_track <- file.path(dir_proy, "track10", "datos")
source(file.path(dir_proy, "00_partidos.R"))

# TRACK10_VAR: "" | ponde | raking (los mismos sufijos que 02_celdas_track.R)
variante <- Sys.getenv("TRACK10_VAR", "")
stopifnot(variante %in% c("", "ponde", "raking"))
suf <- if (variante == "") "" else paste0("_", variante)

x <- readRDS(file.path(dir_track, paste0("datos_track10", suf, ".rds")))
stopifnot(x$modo == modo)
datos <- x$datos
lv <- x$lv
voto_lv <- x$voto_lv
ndraws <- 1000L

tabla <- readRDS(file.path(dir_proy, "datos", "tabla_post_prov.rds"))
prov_ccaa <- readRDS(file.path(dir_proy, "datos", "prov_ccaa.rds"))

# celdas de población, en el mismo orden que 03_datos_stan_track.R
post <- as.data.frame.table(tabla, responseName = "N") |>
  filter(N > 1e-6) |>
  left_join(prov_ccaa, by = "prov")
stopifnot(nrow(post) == datos$P)

fit <- readRDS(file.path(
  dir_track,
  paste0("fit_stan_", modo, "_track10", suf, ".rds")
))$fit
matriz <- function(dm) {
  matrix(dm, nrow(dm), dimnames = list(NULL, colnames(dm)))
}
dv <- matriz(fit$draws(format = "draws_matrix"))
# thinning determinista, como 07_post_celdas.R
dv <- dv[round(seq(1, nrow(dv), length.out = ndraws)), , drop = FALSE]
nd <- nrow(dv)

n_rec <- datos$n_rec
J <- datos$J
P <- nrow(post)

arr <- function(dm, v, n) {
  m <- dm[, paste0(v, "[", rep(1:n, J), ",", rep(1:J, each = n), "]")]
  array(m, c(nrow(dm), n, J))
}
vecs <- function(dm, v, n) dm[, paste0(v, "[", 1:n, "]"), drop = FALSE]

A <- list(
  alpha = vecs(dv, "alpha", J),
  b_mujer = vecs(dv, "b_mujer", J),
  mes = arr(dv, "a_mes", datos$n_mes),
  edad = arr(dv, "a_edad", datos$n_edad),
  edu = arr(dv, "a_edu", datos$n_edu),
  rec = arr(dv, "a_rec", n_rec),
  ccaa = arr(dv, "a_ccaa", datos$n_ccaa),
  prov = arr(dv, "a_prov", datos$n_prov),
  ccaa_rec = arr(dv, "a_ccaa_rec", datos$n_ccaa * n_rec)
)
Tp <- list(
  alpha = dv[, "alpha_t"],
  b = dv[, "b_mujer_t"],
  mes = vecs(dv, "a_mes_t", datos$n_mes),
  edad = vecs(dv, "a_edad_t", datos$n_edad),
  edu = vecs(dv, "a_edu_t", datos$n_edu),
  rec = vecs(dv, "a_rec_t", n_rec),
  ccaa = vecs(dv, "a_ccaa_t", datos$n_ccaa),
  prov = vecs(dv, "a_prov_t", datos$n_prov),
  delta = dv[, "delta"]
)

P_mujer <- datos$P_mujer
P_edad <- datos$P_edad
P_edu <- datos$P_edu
P_rec <- datos$P_rec
P_ccaa <- datos$P_ccaa
P_prov <- datos$P_prov
i_cr <- (P_ccaa - 1) * n_rec + P_rec
mascara <- matrix(datos$P_mascara, P, J) # viene columna a columna

# prob_valida() por filas, como en 07_post_celdas.R
prob <- function(eta) {
  p <- exp(eta - apply(eta, 1, max)) * mascara
  p / rowSums(p)
}

p_celda <- array(
  NA,
  c(nd, P, J),
  list(draw = seq_len(nd), celda = NULL, partido = voto_lv)
)
pv <- matrix(NA, nd, P)
for (d in seq_len(nd)) {
  base <- outer(rep(1, P), A$alpha[d, ]) +
    outer(P_mujer, A$b_mujer[d, ]) +
    matrix(A$mes[d, datos$mes_post, ], P, J, byrow = TRUE) +
    A$edad[d, P_edad, ] +
    A$edu[d, P_edu, ] +
    A$rec[d, P_rec, ] +
    A$ccaa[d, P_ccaa, ] +
    A$prov[d, P_prov, ] +
    A$ccaa_rec[d, i_cr, ]
  p_celda[d, , ] <- prob(base)
  eta_t <- Tp$alpha[d] +
    P_mujer * Tp$b[d] +
    Tp$mes[d, datos$mes_post] +
    Tp$edad[d, P_edad] +
    Tp$edu[d, P_edu] +
    Tp$rec[d, P_rec] +
    Tp$ccaa[d, P_ccaa] +
    Tp$prov[d, P_prov]
  pv[d, ] <- plogis(eta_t + Tp$delta[d])
}

# comprobación: el agregado nacional reproduce v_part del modelo
v_part <- fit$draws("v_part", format = "draws_matrix")[,
  paste0("v_part[1,", seq_along(voto_lv), "]"),
  drop = FALSE
]
v_part <- v_part[round(seq(1, nrow(v_part), length.out = nd)), , drop = FALSE]
dr <- t(sapply(seq_len(nd), function(d) {
  w_d <- pv[d, ] * post$N
  colSums(p_celda[d, , ] * w_d) / sum(w_d)
}))
dif <- abs(100 * colMeans(dr) - colMeans(v_part))
cat(
  "\n== chequeo contra v_part (diferencia máxima en pp):",
  round(100 * max(dif), 2),
  "==\n"
)
stopifnot(max(dif) < 0.01)

cat("\n== electorado, 2026-11 (% voto válido) ==\n")
print(setNames(round(100 * colMeans(dr), 1), voto_lv))

saveRDS(
  list(
    p = p_celda,
    post = post |> select(prov, ccaa, sexo, edad, edu, rec, N),
    voto_lv = voto_lv,
    pv = pv,
    mes = lv$mes,
    fuente = "stan_track10",
    ndraws = nd,
    seed = 2026
  ),
  file.path(dir_track, paste0("post_celdas_track10", suf, ".rds"))
)
cat("\nguardado post_celdas_track10", suf, ".rds\n", sep = "")

# ---------------------------------------------------------------------------
# D'Hondt (copiado de 08_escanos.R)
# ---------------------------------------------------------------------------

p_celda_esc <- p_celda
for (d in seq_len(nd)) {
  p_celda_esc[d, , ] <- p_celda_esc[d, , ] * pv[d, ]
}

umbral <- 0.03

ref13 <- read_csv(
  here::here("2026/10", "ref_provincial_23J_13.csv"),
  show_col_types = FALSE
)
prov_ref <- ref13 |>
  distinct(codigo_provincia, provincia, ccaa, diputados) |>
  arrange(codigo_provincia)
escanos_29n <- c("28" = 38, "11" = 8)
prov_ref <- prov_ref |>
  mutate(
    diputados = coalesce(
      unname(escanos_29n[as.character(codigo_provincia)]),
      diputados
    )
  )
stopifnot(sum(prov_ref$diputados) == 350)

prov_i <- match(
  as.integer(as.character(post$prov)),
  as.integer(prov_ref$codigo_provincia)
)
stopifnot(!anyNA(prov_i))
Amap <- matrix(0, P, nrow(prov_ref))
Amap[cbind(seq_len(P), prov_i)] <- post$N
votos <- array(
  0,
  c(nd, nrow(prov_ref), length(voto_lv)),
  list(draw = NULL, provincia = NULL, partido = voto_lv)
)
for (j in seq_along(voto_lv)) {
  votos[,, j] <- p_celda_esc[,, j] %*% Amap
}

dhondt <- function(votos, escanos) {
  result <- setNames(numeric(length(votos)), names(votos))
  for (i in seq_len(escanos)) {
    ganador <- which.max(votos / (result + 1))
    result[ganador] <- result[ganador] + 1
  }
  result
}

partidos_dh <- setdiff(voto_lv, "OTROS")
esc <- array(
  0L,
  c(nd, nrow(prov_ref), length(partidos_dh)),
  list(draw = NULL, provincia = prov_ref$provincia, partido = partidos_dh)
)
for (d in seq_len(nd)) {
  for (i in seq_len(nrow(prov_ref))) {
    v <- votos[d, i, ]
    names(v) <- voto_lv
    v <- v / sum(v)
    v[v < umbral] <- 0
    v["OTROS"] <- 0
    esc[d, i, ] <- dhondt(v, prov_ref$diputados[i])[partidos_dh]
  }
}
totales <- apply(esc, c(1, 3), sum)
stopifnot(all(rowSums(totales) == 350))

etq <- c(
  PP = "PP",
  PSOE = "PSOE",
  VOX = "VOX",
  SUMAR = "SUMAR",
  PODEMOS = "PODEMOS",
  ERC = "ERC",
  JUNTS = "Junts",
  BILDU = "EH Bildu",
  PNV = "PNV",
  BNG = "BNG",
  CCA = "CC",
  AA = "AA",
  UPN = "UPN"
)
etq <- etq[partidos_dh]

medias <- colMeans(totales)
base_esc <- floor(medias)
extra <- rank(-(medias - base_esc), ties.method = "first") <=
  round(sum(medias)) - sum(base_esc)
resumen <- tibble(
  partido = factor(
    etq[partidos_dh],
    levels = etq[partidos_dh][order(medias, decreasing = TRUE)]
  ),
  mediana = apply(totales, 2, median),
  media = unname(medias),
  q05 = apply(totales, 2, quantile, 0.05),
  q95 = apply(totales, 2, quantile, 0.95),
  escanos = unname(base_esc + extra),
  p_mas_esc = sapply(seq_along(partidos_dh), function(j) {
    m <- apply(totales, 1, max)
    empate <- rowSums(totales == m)
    mean((totales[, j] == m) / empate)
  })
)

izq <- intersect(
  c(
    "PSOE",
    "SUMAR",
    "PODEMOS",
    "ERC",
    "JUNTS",
    "BILDU",
    "PNV",
    "BNG",
    "CCA",
    "AA"
  ),
  colnames(totales)
)
bloques_d <- cbind(
  derecha = totales[, "PP"] + totales[, "VOX"],
  izquierda = rowSums(totales[, izq, drop = FALSE])
)
mayorias <- tibble(
  mayoria = c("PP solo >= 176", "PP + VOX >= 176", "Investidura >= 176"),
  prob = c(
    mean(totales[, "PP"] >= 176),
    mean(bloques_d[, "derecha"] >= 176),
    mean(bloques_d[, "izquierda"] >= 176)
  )
)

provincias <- bind_rows(lapply(seq_len(nrow(prov_ref)), function(i) {
  v <- 100 * votos[, i, partidos_dh] / rowSums(votos[, i, ])
  m <- apply(v, 1, max)
  empate <- rowSums(v == m)
  tibble(
    codigo_provincia = prov_ref$codigo_provincia[i],
    provincia = prov_ref$provincia[i],
    ccaa = prov_ref$ccaa[i],
    diputados = prov_ref$diputados[i],
    partido = factor(etq[partidos_dh], levels = levels(resumen$partido)),
    voto_mediana = apply(v, 2, median),
    escanos_mediana = apply(esc[, i, ], 2, median),
    p_gana = sapply(seq_along(partidos_dh), function(j) {
      mean((v[, j] == m) / empate)
    }),
    p_escano = colMeans(esc[, i, ] > 0)
  )
}))

cat("\n== escaños Congreso, MRP tracking d10, con participación ==\n")
print(as.data.frame(resumen), row.names = FALSE)
cat("\n== probabilidad de cada mayoría ==\n")
print(as.data.frame(mayorias), row.names = FALSE)

write_csv(
  resumen,
  file.path(dir_proy, "track10", "escanos_track10_resumen.csv")
)
write_csv(
  mayorias,
  file.path(dir_proy, "track10", "escanos_track10_mayorias.csv")
)
write_csv(
  provincias,
  file.path(dir_proy, "track10", "escanos_track10_provincias.csv")
)
saveRDS(
  list(
    totales = totales,
    esc = esc,
    votos = votos,
    prov_ref = prov_ref,
    resumen = resumen,
    mayorias = mayorias,
    umbral = umbral,
    mes = lv$mes
  ),
  file.path(dir_track, paste0("estim_escanos_track10", suf, ".rds"))
)

colores <- c(
  "PP" = "#005999",
  "PSOE" = "#FF0126",
  "VOX" = "#51962A",
  "SUMAR" = "#A00B85",
  "PODEMOS" = "#6F2C91",
  "ERC" = "#F5A21D",
  "Junts" = "#00E0D1",
  "EH Bildu" = "#00A56D",
  "PNV" = "#008141",
  "BNG" = "#B5C9E4",
  "CC" = "#D44A20",
  "AA" = "#7A9A01",
  "UPN" = "#999999"
)

todo <- as_tibble(totales) |>
  mutate(.draw = row_number()) |>
  pivot_longer(-.draw, names_to = "partido", values_to = "escanos") |>
  mutate(
    partido = etq[partido],
    partido = factor(partido, levels = levels(resumen$partido))
  )

p_esc <- todo |>
  ggplot(aes(x = escanos, y = partido, fill = partido)) +
  stat_halfeye(
    density = "histogram",
    breaks = breaks_fixed(width = 1),
    align = align_center(at = 0),
    normalize = "groups",
    height = 0.6,
    .width = c(0.5, 0.9),
    alpha = 0.8
  ) +
  geom_label(
    data = resumen,
    aes(x = escanos, y = partido, label = escanos),
    inherit.aes = FALSE,
    size = 3,
    fill = "white"
  ) +
  scale_fill_manual(values = colores, guide = "none") +
  labs(
    title = paste0(
      "Escaños del Congreso: MRP con el tracking 40dB del Día 10",
      if (suf != "") paste0(" (ponderación: ", variante, ")") else ""
    ),
    subtitle = paste0(
      lv$mes,
      ", con participación. La cifra etiquetada es la media (suma 350)."
    ),
    x = "Escaños",
    y = NULL
  ) +
  theme_minimal(base_size = 12)

ggsave(
  file.path(dir_proy, "track10", paste0("escanos_track10", suf, ".png")),
  p_esc,
  width = 8,
  height = 5.5,
  dpi = 200
)
cat(
  "\nguardados escanos_track10_*.csv, escanos_track10.png y estim_escanos_track10.rds\n"
)

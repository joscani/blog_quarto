# Datos falsos para probar la variante por bloques (recuerdo latente).
#
# Mismas 39.398 entrevistas del modelo de voto (prov, sexo, edad, estudios, tramo,
# seguro/dudoso y bloque de recuerdo). Se inventan el recuerdo verdadero, el voto y
# el recuerdo declarado con parámetros conocidos:
#   1. dentro de cada bloque, recuerdo verdadero ~ mezcla de la tabla en la celda
#      (tabla_ideol_3584.rds): es el supuesto del modelo;
#   2. voto ~ modelo base (media posterior de draws_3584_ideol_nuts.npz) con el
#      recuerdo verdadero;
#   3. verdadero SUMAR que vota PSOE declara PSOE con prob. M_IZQ; verdadero PP que
#      vota VOX declara VOX con prob. M_DER.
# Límite: la prueba es dentro del modelo (el supuesto 1 se cumple por construcción).
#
# Salidas: datos/falsos_rl.rds (micro), datos/falsos_rl_verdad.rds
#   Rscript 2026/11/mrp-preelectoral-cis/14_falsos_rl.R

suppressMessages({
  library(dplyr)
  library(tidyr)
})
reticulate::use_virtualenv("~/.virtualenvs/r-mrp-numpyro", required = TRUE)
source("2026/11/mrp-preelectoral-cis/00_partidos.R")
source("2026/11/mrp-preelectoral-cis/funciones_mrp.R")
dir_datos <- "2026/11/mrp-preelectoral-cis/datos"
M_IZQ <- 0.60
M_DER <- 0.40
set.seed(2611)

x <- readRDS(file.path(dir_datos, "celdas_3584_ideol.rds"))
lv <- x$lv
par <- medias_draws(lee_draws(file.path(dir_datos, "draws_3584_ideol_nuts.npz")))

ent <- x$celdas |>
  mutate(n = rowSums(x$datos$y)) |>
  select(prov, ccaa, sexo, edad, edu, rec, seg, ideol3, n) |>
  uncount(n)
stopifnot(nrow(ent) == sum(x$datos$y))

# 1. recuerdo verdadero
tab <- readRDS(file.path(dir_datos, "tabla_ideol_3584.rds")) |>
  mutate(clave = paste(prov, sexo, edad, edu, ideol3))
clave <- with(ent, paste(prov, sexo, edad, edu, ideol3))
n_tabla <- function(r) {
  t_r <- tab[tab$rec == r, ]
  v <- t_r$N[match(clave, t_r$clave)]
  ifelse(is.na(v), 0, v)
}
N <- vapply(c("PSOE", "SUMAR", "PP", "VOX"), n_tabla, numeric(nrow(ent)))
rec0 <- as.character(ent$rec)
lat_i <- rec0 %in% c("PSOE", "SUMAR") & N[, "PSOE"] > 0 & N[, "SUMAR"] > 0
lat_d <- rec0 %in% c("PP", "VOX") & N[, "PP"] > 0 & N[, "VOX"] > 0
verd <- rec0
u <- runif(nrow(ent))
verd[lat_i] <- ifelse(u[lat_i] < N[lat_i, "SUMAR"] / (N[lat_i, "SUMAR"] + N[lat_i, "PSOE"]), "SUMAR", "PSOE")
verd[lat_d] <- ifelse(u[lat_d] < N[lat_d, "PP"] / (N[lat_d, "PP"] + N[lat_d, "VOX"]), "PP", "VOX")

# 2. voto con el recuerdo verdadero
cel <- ent |> mutate(rec = factor(verd, levels = lv$rec))
i <- indices_celdas(cel, lv)
off <- ifelse(mascara_29n()[cel$prov, ] == 1, 0, -20)
pr <- prob_celdas(par, i, off)
p <- ifelse(matrix(cel$seg == "dudoso", nrow(cel), ncol(off)), pr$dudoso, pr$seguro)
stopifnot(max(abs(rowSums(p) - 1)) < 1e-8)
# categórica con Gumbel
g <- log(p) - log(-log(matrix(runif(length(p)), nrow(p))))
voto <- partidos_29n[max.col(g, ties.method = "first")]

# 3. recuerdo declarado
u2 <- runif(nrow(ent))
decl <- verd
decl[lat_i & verd == "SUMAR" & voto == "PSOE" & u2 < M_IZQ] <- "PSOE"
decl[lat_d & verd == "PP" & voto == "VOX" & u2 < M_DER] <- "VOX"

falsos <- ent |>
  mutate(rec = factor(decl, levels = lv$rec), voto_sim = factor(voto, levels = partidos_29n))
pct <- function(v, a, b) round(100 * sum(v == a) / sum(v %in% c(a, b)), 1)
cat("PSOE/(PSOE+SUMAR): verdadero", pct(verd, "PSOE", "SUMAR"), " declarado", pct(decl, "PSOE", "SUMAR"),
    "  (real 3584:", pct(rec0, "PSOE", "SUMAR"), ")\n")
cat("VOX/(PP+VOX): verdadero", pct(verd, "VOX", "PP"), " declarado", pct(decl, "VOX", "PP"),
    "  (real 3584:", pct(rec0, "VOX", "PP"), ")\n")
cat("cambian de recuerdo: izq", sum(decl != verd & lat_i), " der", sum(decl != verd & lat_d), "\n")
stopifnot(sum(decl != verd & !(lat_i | lat_d)) == 0)
saveRDS(falsos, file.path(dir_datos, "falsos_rl.rds"))
saveRDS(list(par = par, m_izq = M_IZQ, m_der = M_DER, verd = verd, voto = voto),
        file.path(dir_datos, "falsos_rl_verdad.rds"))
cat("guardados falsos_rl.rds y falsos_rl_verdad.rds en", dir_datos, "\n")

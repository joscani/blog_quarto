# Datos de modelo para mrp_cis.stan con el tracking del Día 10 (una sola casa).
# Adaptado de la rama solo_cis de 06_stan_datos.R: sin efecto casa ni filas
# mezcla (todas las filas traen provincia), mes único (2026-11).
#
# Salida: datos/datos_track10.rds
#
#   Rscript 2026/11/mrp-multiencuesta/track10/03_datos_stan_track.R

library(dplyr)

dir_proy <- here::here("2026/11/mrp-multiencuesta")
dir_track <- file.path(dir_proy, "track10", "datos")
source(file.path(dir_proy, "00_partidos.R"))

# TRACK10_VAR: "" | ponde | raking (los mismos sufijos que 02_celdas_track.R)
variante <- Sys.getenv("TRACK10_VAR", "")
stopifnot(variante %in% c("", "ponde", "raking"))
suf <- if (variante == "") "" else paste0("_", variante)

celdas <- readRDS(file.path(
  dir_track,
  paste0("celdas_voto_track", suf, ".rds")
))
cp <- readRDS(file.path(dir_track, paste0("celdas_part_track", suf, ".rds")))
tabla <- readRDS(file.path(dir_proy, "datos", "tabla_post_prov.rds"))
prov_ccaa <- readRDS(file.path(dir_proy, "datos", "prov_ccaa.rds"))

voto_lv <- setdiff(partidos_lv, "AC")
territorio_mod <- territorio[names(territorio) != "AC"]
stopifnot(identical(colnames(celdas$y), voto_lv))

# ---------------------------------------------------------------------------
# Población para postestratificar (misma tabla que en producción)
# ---------------------------------------------------------------------------

post <- as.data.frame.table(tabla, responseName = "N") |>
  filter(N > 1e-6) |>
  left_join(prov_ccaa, by = "prov")

mascara <- sapply(voto_lv, function(p) {
  if (p %in% names(territorio_mod)) {
    as.numeric(post$ccaa %in% territorio_mod[[p]])
  } else {
    rep(1, nrow(post))
  }
})

# ---------------------------------------------------------------------------
# Datos para mrp_cis.stan
# ---------------------------------------------------------------------------

lv <- list(
  mes = "2026-11",
  edad = levels(celdas$edad),
  edu = levels(celdas$edu),
  rec = rec_lv,
  ccaa = levels(prov_ccaa$ccaa),
  prov = levels(prov_ccaa$prov)
)
idx <- function(x, niveles) {
  i <- match(as.character(x), niveles)
  stopifnot(!anyNA(i))
  i
}

off <- sapply(voto_lv, function(p) {
  if (p %in% names(territorio_mod)) {
    celdas[[paste0("off_", p)]]
  } else {
    rep(0, nrow(celdas))
  }
})

# Participación: se calibra a la del 23-J entre residentes (70,4 %), como en
# producción; PART_OBJ para escenarios
part_obj <- as.numeric(Sys.getenv("PART_OBJ", "0.704"))

datos <- list(
  prior_only = 0L,
  sd_exponencial = 0L, # priors = "nuevo"
  s_alpha = 1,
  s_sd_rec = 2,
  s_sd_main = 0.5,
  s_sd_int = 0.25,
  N = nrow(celdas),
  J = length(voto_lv),
  y = unname(celdas$y),
  mujer = as.numeric(celdas$sexo == "M"),
  n_mes = 1L,
  n_edad = length(lv$edad),
  n_edu = length(lv$edu),
  n_rec = length(lv$rec),
  n_ccaa = length(lv$ccaa),
  n_prov = length(lv$prov),
  mes = rep(1L, nrow(celdas)),
  edad = idx(celdas$edad, lv$edad),
  edu = idx(celdas$edu, lv$edu),
  rec = idx(celdas$rec, lv$rec),
  ccaa = idx(celdas$ccaa, lv$ccaa),
  prov = idx(celdas$prov, lv$prov),
  off = unname(off),
  con_part = 1L,
  NT = nrow(cp),
  t_n = cp$n,
  t_k = cp$k,
  t_mujer = as.numeric(cp$sexo == "M"),
  t_mes = rep(1L, nrow(cp)),
  t_edad = idx(cp$edad, lv$edad),
  t_edu = idx(cp$edu, lv$edu),
  t_rec = idx(cp$rec, lv$rec),
  t_ccaa = idx(cp$ccaa, lv$ccaa),
  t_prov = idx(cp$prov, lv$prov),
  part_obj = part_obj,
  P = nrow(post),
  P_N = post$N,
  P_mujer = as.numeric(post$sexo == "M"),
  P_edad = idx(post$edad, lv$edad),
  P_edu = idx(post$edu, lv$edu),
  P_rec = idx(post$rec, lv$rec),
  P_ccaa = idx(post$ccaa, lv$ccaa),
  P_prov = idx(post$prov, lv$prov),
  P_mascara = unname(mascara),
  mes_post = 1L
)
stopifnot(all(celdas$n > 0), all(cp$n > 0), cp$k <= cp$n)

cat(
  "celdas de voto:",
  datos$N,
  " entrevistas:",
  sum(celdas$n),
  "\n"
)
cat(
  "celdas de participación:",
  datos$NT,
  " entrevistas:",
  sum(cp$n),
  " dicen 10:",
  round(100 * sum(cp$k) / sum(cp$n), 1),
  "%\n"
)
cat("celdas de población:", datos$P, "  part_obj:", part_obj, "\n")

saveRDS(
  list(
    modo = "nuts",
    priors = "nuevo",
    datos = datos,
    lv = lv,
    voto_lv = voto_lv
  ),
  file.path(dir_track, paste0("datos_track10", suf, ".rds"))
)
cat(
  "\nguardado",
  file.path(dir_track, paste0("datos_track10", suf, ".rds")),
  "\n"
)

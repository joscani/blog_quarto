# Celdas del tracking del Día 10 para mrp_cis.stan (una sola casa).
# Adaptado de 03_celdas.R, con tres simplificaciones:
#   - todas las filas traen provincia: no hay pesos de mezcla (p1..p9, w1..w9);
#   - el tracking ofrece AA en el cuestionario: no hay máscara sin_aa;
#   - una sola casa y un solo mes: no entran en la clave.
#
# TRACK10_VAR pondera las celdas (por defecto, sin pesar, como producción):
#   - "ponde"  : la ponde del fichero (el raking sociodemográfico de 40dB,
#                sin recuerdo ni estudios);
#   - "raking" : raking IPF propio a los márgenes de la tabla de
#                postestratificación (provincia, sexo, edad, edu y recuerdo).
# Los pesos entran como pseudo-recuentos (x 100, redondeo por celda): los
# puntos comparan limpio pero los intervalos se estrechan artificialmente
# (la verosimilitud cree que hay 100x más entrevistas).
#
# Salidas: datos/celdas_voto_track.rds y datos/celdas_part_track.rds
# (con sufijo _ponde / _raking si TRACK10_VAR)
#
#   Rscript 2026/11/mrp-multiencuesta/track10/02_celdas_track.R
#   TRACK10_VAR=ponde  Rscript ...
#   TRACK10_VAR=raking Rscript ...

library(dplyr)
library(tidyr)

dir_proy <- here::here("2026/11/mrp-multiencuesta")
dir_track <- file.path(dir_proy, "track10", "datos")
source(file.path(dir_proy, "00_partidos.R")) # partidos_lv, rec_lv, territorio

variante <- Sys.getenv("TRACK10_VAR", "")
stopifnot(variante %in% c("", "ponde", "raking"))
suf <- if (variante == "") "" else paste0("_", variante)

enc <- readRDS(file.path(dir_track, "enc_track10.rds"))
tabla <- readRDS(file.path(dir_proy, "datos", "tabla_post_prov.rds"))
prov_ccaa <- readRDS(file.path(dir_proy, "datos", "prov_ccaa.rds"))

voto_lv <- setdiff(partidos_lv, "AC") # AC no se pregunta: va con OTROS
territorio_mod <- territorio[names(territorio) != "AC"]
prov_lv <- levels(prov_ccaa$prov)
stopifnot(all(!is.na(enc$prov)), all(enc$prov %in% seq_len(50)))

# ---------------------------------------------------------------------------
# Pesos de entrevista (1, ponde o raking IPF a los márgenes de la tabla)
# ---------------------------------------------------------------------------

escala <- 100 # pseudo-recuentos: w x 100, redondeo por celda

if (variante == "") {
  enc$w_num <- 1
} else if (variante == "ponde") {
  enc$w_num <- enc$peso
} else {
  # Raking IPF a los márgenes de la tabla de postestratificación, sobre las
  # filas con las cinco variables completas (la muestra del modelo)
  filas <- which(
    !is.na(enc$sexo) & !is.na(enc$edad) & !is.na(enc$edu) & !is.na(enc$rec)
  )
  d_rak <- enc[filas, ]
  # La tabla se recorta a 50 provincias: Ceuta y Melilla tienen población en
  # la tabla pero ninguna entrevista (el universo del tracking las excluye);
  # con sus márgenes cruzados el IPF no converge (~0,13 % de la población)
  tabla_rak <- tabla[dimnames(tabla)$prov %in% as.character(1:50), , , , ]
  # márgenes objetivo (misma dimnames order que tabla: prov, sexo, edad, edu, rec)
  margen <- function(dim) {
    m <- apply(tabla_rak, dim, sum)
    data.frame(nivel = names(m), target = as.numeric(m))
  }
  dims <- list(
    prov = match(as.character(d_rak$prov), dimnames(tabla)[[1]]),
    sexo = as.character(d_rak$sexo),
    edad = as.character(d_rak$edad),
    edu = as.character(d_rak$edu),
    rec = as.character(d_rak$rec)
  )
  w <- rep(1, nrow(d_rak))
  for (it in 1:200) {
    delta_max <- 0
    for (nombre in names(dims)) {
      m <- margen(which(names(dimnames(tabla)) == nombre))
      x <- as.character(dims[[nombre]])
      # fila sin nivel (no debería pasar con las comprobaciones de 01)
      obs <- tapply(w, x, sum)[m$nivel]
      obs[is.na(obs)] <- 0
      if (any(obs == 0)) {
        stop("nivel de ", nombre, " sin observaciones: ", m$nivel[obs == 0])
      }
      adj <- m$target / obs
      if (max(abs(adj - 1)) > delta_max) {
        delta_max <- max(abs(adj - 1))
      }
      for (l in m$nivel) {
        i <- which(x == l)
        w[i] <- w[i] * (m$target[m$nivel == l] / sum(w[i]))
      }
    }
    if (delta_max < 1e-6) break
  }
  stopifnot(it < 200, !anyNA(w))
  enc$w_num <- NA_real_
  enc$w_num[filas] <- w * nrow(d_rak) / sum(w) # normaliza a n de la muestra
  cat("\n== raking IPF: convergió en", it, "iteraciones ==\n")
  print(summary(enc$w_num[filas]))
}

cat(
  "\nvariante:",
  if (variante == "") "sin pesar (producción)" else variante,
  "\n"
)

# ---------------------------------------------------------------------------
# 1. Celdas de voto
# ---------------------------------------------------------------------------

dat <- enc |>
  filter(!is.na(voto), !is.na(sexo), !is.na(edad), !is.na(edu), !is.na(rec)) |>
  mutate(prov = factor(prov, levels = prov_lv))

cat("\n== entrevistas usadas para el voto ==\n")
print(nrow(dat))

if (variante == "") {
  celdas <- dat |>
    count(ccaa, prov, sexo, edad, edu, rec, voto) |>
    pivot_wider(names_from = voto, values_from = n, values_fill = 0)
} else {
  # pseudo-recuentos: cada entrevista pesa w_num x escala, redondeo por celda
  celdas <- dat |>
    group_by(ccaa, prov, sexo, edad, edu, rec, voto) |>
    summarise(v = sum(w_num) * escala, .groups = "drop") |>
    mutate(v = round(v)) |>
    pivot_wider(names_from = voto, values_from = v, values_fill = 0)
}
for (p in setdiff(voto_lv, names(celdas))) {
  celdas[[p]] <- 0L
}
celdas$y <- as.matrix(celdas[, voto_lv])
celdas$n <- rowSums(celdas$y)

cat(
  "\nfilas agregadas:",
  nrow(celdas),
  " (",
  round(nrow(celdas) / nrow(dat), 2),
  "por entrevista )\n"
)

# Offsets territoriales: 0 en su CCAA, -20 fuera (ceros estructurales)
for (p in names(territorio_mod)) {
  celdas[[paste0("off_", p)]] <- ifelse(
    celdas$ccaa %in% territorio_mod[[p]],
    0,
    -20
  )
}

# Comprobación: la tabla de postestratificación cubre todas las celdas del
# tracking (la muestra puede tener celdas sin población, pero no al revés)
post_cols <- as.data.frame.table(tabla, responseName = "N") |>
  filter(N > 1e-6)
clave_post <- post_cols |>
  left_join(prov_ccaa, by = "prov") |>
  unite("k", sexo, edad, edu, rec, ccaa, sep = "|") |>
  pull(k)
clave_muestra <- celdas |>
  unite("k", sexo, edad, edu, rec, ccaa, sep = "|") |>
  pull(k)
cat(
  "celdas de muestra sin población:",
  sum(!clave_muestra %in% clave_post),
  "\n"
)

saveRDS(celdas, file.path(dir_track, paste0("celdas_voto_track", suf, ".rds")))

# ---------------------------------------------------------------------------
# 2. Celdas de participación ("10, seguro que voto")
# ---------------------------------------------------------------------------

celdas_part <- enc |>
  filter(
    !is.na(vota_seguro),
    !is.na(sexo),
    !is.na(edad),
    !is.na(edu),
    !is.na(rec)
  ) |>
  mutate(prov = factor(prov, levels = prov_lv)) |>
  group_by(ccaa, prov, sexo, edad, edu, rec) |>
  summarise(
    n = if (variante == "") n() else round(sum(w_num) * escala),
    k = if (variante == "") {
      sum(vota_seguro)
    } else {
      round(sum(w_num * vota_seguro) * escala)
    },
    .groups = "drop"
  )

cat("\n== celdas de participación ==\n")
print(
  celdas_part |>
    summarise(
      pseudo_entrevistas = sum(n),
      pct_seguro = round(100 * sum(k) / sum(n), 1),
      filas = n()
    )
)
saveRDS(
  celdas_part,
  file.path(dir_track, paste0("celdas_part_track", suf, ".rds"))
)
cat(
  "\nguardados celdas_voto_track",
  suf,
  ".rds y celdas_part_track",
  suf,
  ".rds\n",
  sep = ""
)

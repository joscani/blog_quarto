# Tabla de postestratificación con el 3584 como semilla (fase 1, 23 nov 2026).
#
# Igual que mrp-multiencuesta/02_poblacion_raking.R con NIVEL_SEMILLA=mn_<modelo>,
# pero P(rec | CCAA, sexo, edad, estudios) sale del 3584 (≈ 43.000 entrevistas
# de 21+ con recuerdo) en vez del CIS acumulado (15.540).
#   semilla = T1 (censo prov x sexo x edad x edu) x P(rec | celda)  ->  IPF con
#   T1 y T2 (prov x recuerdo del 23-J). Mismos targets: targets_prov.rds.
# La semilla cuenta entrevistas, sin pesos (como el original).
#
# Variables de entorno: MODELO (completo por defecto; aditivo, simple).
#   LAMBDA (1 por defecto): ponderación parcial por recuerdo (1 dic 2026). El
#   objetivo T2 pasa a ser LAMBDA * 23-J + (1 - LAMBDA) * recuerdo declarado,
#   con el recuerdo declarado = margen prov x rec de la semilla (censo x
#   P(rec | celda) del 3584). Con LAMBDA < 1 la salida lleva el sufijo _lamXXX.
# Salida (nueva, no reescribe nada de mrp-multiencuesta):
#   datos/tabla_post_3584_mn_<modelo>.rds  (array prov x sexo x edad x edu x rec)
#
#   Rscript 2026/11/mrp-preelectoral-cis/01b_tabla_3584.R

suppressMessages({
  library(dplyr)
  library(mipfp)
})
source("2026/11/mrp-multiencuesta/00_partidos.R") # rec_lv, territorio
source("2026/11/mrp-multiencuesta/semilla_multinivel.R") # p_rec_multinivel

modelo <- Sys.getenv("MODELO", "completo")
dir_multi <- "2026/11/mrp-multiencuesta/datos"
dir_datos <- "2026/11/mrp-preelectoral-cis/datos"
lambda <- as.numeric(Sys.getenv("LAMBDA", "1"))
stopifnot(lambda >= 0, lambda <= 1)
f_out <- file.path(dir_datos, paste0("tabla_post_3584_mn_", modelo,
                                     if (lambda < 1) sprintf("_lam%03d", round(100 * lambda)) else "", ".rds"))

tg <- readRDS(file.path(dir_multi, "targets_prov.rds"))
prov_ccaa <- readRDS(file.path(dir_multi, "prov_ccaa.rds"))
t1 <- xtabs(N ~ prov + sexo + edad + edu, tg$pob_prov)
t2 <- xtabs(N ~ prov + rec, tg$rec_prov)
dn <- c(dimnames(t1), list(rec = dimnames(t2)$rec))
dims <- lengths(dn)
stopifnot(identical(dn$rec, rec_lv), identical(dimnames(t2)$prov, dn$prov))

# Semilla: entrevistas del 3584 con todas las variables. CCAA con los nombres de
# prov_ccaa.rds (los que usa `territorio`).
mic <- readRDS(file.path(dir_datos, "micro_3584.rds"))
sem_dat <- mic |>
  filter(!is.na(sexo), !is.na(edad), !is.na(edu), !is.na(rec)) |>
  mutate(ccaa = as.character(prov_ccaa$ccaa[match(prov, as.integer(as.character(prov_ccaa$prov)))]))
stopifnot(!anyNA(sem_dat$ccaa))
cat("entrevistas en la semilla:", nrow(sem_dat), "de", nrow(mic),
    " (21+:", sum(sem_dat$edad != "18-20"), ")\n")

ccaa_fila <- as.character(prov_ccaa$ccaa[match(dn$prov, as.character(prov_ccaa$prov))])
t0 <- Sys.time()
p_mn <- p_rec_multinivel(sem_dat, sort(unique(ccaa_fila)), dn$sexo, dn$edad, dn$edu, dn$rec,
                         territorio, modelo = modelo, detalle = TRUE)
cat("glmmTMB:", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")
cat("sd del modelo multinivel:\n")
print(round(attr(p_mn, "sd"), 3))

semilla <- array(as.vector(t1), dims, dn) * array(p_mn[ccaa_fila, , , , ], dims, dn)
for (p in intersect(names(territorio), dn$rec)) {
  stopifnot(all(semilla[!ccaa_fila %in% territorio[[p]], , , , p] == 0))
}
stopifnot(all(semilla[, , "18-20", , setdiff(dn$rec, "NO_PODIA")] == 0),
          all(semilla[, , setdiff(dn$edad, "18-20"), , "NO_PODIA"] == 0))

if (lambda < 1) {
  decl <- apply(semilla, c(1, 5), sum)
  stopifnot(identical(unname(dimnames(decl)), unname(dimnames(t2))))
  # Ceros del 23-J (VOX no se presentó en S/C de Tenerife): siguen a cero; el
  # declarado se reescala por provincia al total de la provincia.
  # NO_PODIA (los 18-20) se fija al del 23-J y el resto se reescala dentro de
  # la provincia.
  decl[t2 == 0] <- 0
  otros <- setdiff(colnames(decl), "NO_PODIA")
  decl[, otros] <- decl[, otros] / rowSums(decl[, otros]) * (rowSums(t2) - t2[, "NO_PODIA"])
  decl[, "NO_PODIA"] <- t2[, "NO_PODIA"]
  t2_23j <- t2
  t2 <- lambda * t2 + (1 - lambda) * decl
  # NO_PODIA = 18-20 en la semilla y en el 23-J: no debe moverse
  stopifnot(abs(sum(t2) - sum(t2_23j)) < 1, max(abs(t2[, "NO_PODIA"] - t2_23j[, "NO_PODIA"])) < 1)
  cat(sprintf("LAMBDA = %.2f: recuerdo nacional (%% del censo) 23-J / declarado / objetivo\n", lambda))
  print(round(100 * cbind(j23 = colSums(t2_23j), declarado = colSums(decl), objetivo = colSums(t2)) / sum(t2), 1))
}

fit <- Ipfp(
  seed = semilla / sum(semilla),
  target.list = list(c(1, 2, 3, 4), c(1, 5)),
  target.data = list(t1 / sum(t1), t2 / sum(t2)),
  iter = 1000, tol = 1e-10, print = FALSE
)
tabla <- fit$x.hat * sum(t1)
err1 <- max(abs(apply(tabla, 1:4, sum) - t1))
err2 <- max(abs(apply(tabla, c(1, 5), sum) - t2))
cat("IPF: iteraciones", length(fit$evol.stp.crit), "  error máximo T1", signif(err1, 3),
    " T2", signif(err2, 3), "personas\n")
stopifnot(err1 < 1, err2 < 1, !anyNA(tabla), all(tabla >= 0))

saveRDS(tabla, f_out)
cat("guardado:", f_out, "\n")

# Comparación con las tablas de mrp-multiencuesta: % de recuerdo dentro de cada edad
# (España). Solo lectura.
pct_edad_rec <- function(x) round(100 * prop.table(apply(x, c(3, 5), sum), 1), 1)
cat("\n== % de recuerdo por edad: tabla nueva (3584) ==\n")
print(pct_edad_rec(tabla)[, c("PP", "PSOE", "VOX", "SUMAR", "ABST")])
for (f in c("tabla_post_prov.rds", "tabla_post_prov_semilla_mn_completo.rds")) {
  vieja <- readRDS(file.path(dir_multi, f))
  dif <- pct_edad_rec(tabla) - pct_edad_rec(vieja)
  cat("\n== diferencia en puntos, nueva − ", f, " ==\n", sep = "")
  print(dif[, c("PP", "PSOE", "VOX", "SUMAR", "ABST")])
}

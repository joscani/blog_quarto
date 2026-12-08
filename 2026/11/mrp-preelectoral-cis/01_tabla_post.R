# Tabla de postestratificación provincia x sexo x edad x estudios x recuerdo
# con la semilla como argumento.
#
# Es el paso 4-5 de mrp-multiencuesta/02_poblacion_raking.R (semilla e IPF)
# convertido en función. Los targets no cambian y se leen ya calculados de
# mrp-multiencuesta/datos/targets_prov.rds:
#   T1: provincia x sexo x edad x estudios (Censo 2024)
#   T2: provincia x recuerdo del 23-J (resultados por municipio, CER)
#
# La semilla solo aporta la asociación entre variables dentro de cada
# provincia. Con el 3584 (45.074 entrevistas, ~870 por provincia) se espera
# mejor asociación que con el CIS acumulado (~17.000).
#
# Al ejecutar el script se hace la prueba de regresión: con la semilla del
# CIS acumulado y alpha = 0,5 debe salir mrp-multiencuesta/datos/tabla_post_prov.rds.
#
#   Rscript 2026/11/mrp-preelectoral-cis/01_tabla_post.R

library(dplyr)
library(mipfp)

dir_multi <- "2026/11/mrp-multiencuesta/datos"
source("2026/11/mrp-multiencuesta/00_partidos.R") # rec_lv, territorio (del recuerdo)

# sem_dat: una fila por entrevista con prov (1..52), sexo, edad, edu, rec.
#   peso: NULL para contar entrevistas (como el original) o el nombre de una
#   columna de pesos.
# alpha: peso de la independencia en la mezcla que suaviza la semilla.
# Devuelve el array prov x sexo x edad x edu x rec con población (electores).
raking_prov <- function(sem_dat, alpha = 0.5, peso = NULL, tg = readRDS(file.path(dir_multi, "targets_prov.rds")),
                        prov_ccaa = readRDS(file.path(dir_multi, "prov_ccaa.rds")), verboso = TRUE) {
  prov_lv <- levels(tg$pob_prov$prov)
  sem_dat <- sem_dat |>
    filter(!is.na(prov), !is.na(sexo), !is.na(edad), !is.na(edu), !is.na(rec)) |>
    mutate(
      prov = factor(prov, levels = prov_lv),
      sexo = factor(sexo, levels = levels(tg$pob_prov$sexo)),
      edad = factor(edad, levels = levels(tg$pob_prov$edad)),
      edu = factor(edu, levels = levels(tg$pob_prov$edu)),
      rec = factor(rec, levels = rec_lv)
    )
  sem_dat$.w <- if (is.null(peso)) 1 else sem_dat[[peso]]
  stopifnot(!anyNA(sem_dat$prov), !anyNA(sem_dat$rec))

  semilla_encuesta <- xtabs(.w ~ prov + sexo + edad + edu + rec, sem_dat)
  dims <- dim(semilla_encuesta)
  dn <- dimnames(semilla_encuesta)
  if (verboso) {
    cat("entrevistas en la semilla:", nrow(sem_dat), "  celdas:", length(semilla_encuesta),
        sprintf("  vacías: %.0f%%\n", 100 * mean(semilla_encuesta == 0)))
  }

  # Suavizado: mezcla con la independencia
  semilla <- alpha * array(1, dims, dn) / length(semilla_encuesta) +
    (1 - alpha) * semilla_encuesta / sum(semilla_encuesta)

  # Ceros estructurales: 18-20 años <-> no podía votar
  i18 <- which(dn$edad == "18-20")
  inp <- which(dn$rec == "NO_PODIA")
  semilla[, , i18, , -inp] <- 0
  semilla[, , -i18, , inp] <- 0
  # Partidos regionales del 23-J fuera de su comunidad
  ccaa_de_prov <- as.character(prov_ccaa$ccaa[match(dn$prov, as.character(prov_ccaa$prov))])
  stopifnot(!anyNA(ccaa_de_prov))
  for (p in intersect(names(territorio), dn$rec)) {
    semilla[!ccaa_de_prov %in% territorio[[p]], , , , p] <- 0
  }

  t1 <- xtabs(N ~ prov + sexo + edad + edu, tg$pob_prov)
  t2 <- xtabs(N ~ prov + rec, tg$rec_prov)
  # Ipfp empareja por posición: los nombres tienen que coincidir en orden
  stopifnot(
    identical(dimnames(t1)$prov, dn$prov), identical(dimnames(t1)$sexo, dn$sexo),
    identical(dimnames(t1)$edad, dn$edad), identical(dimnames(t1)$edu, dn$edu),
    identical(dimnames(t2)$prov, dn$prov), identical(dimnames(t2)$rec, dn$rec)
  )

  # En proporciones y reescalado al final (mipfp y el redondeo de 1e-08)
  fit <- Ipfp(
    seed = semilla / sum(semilla),
    target.list = list(c(1, 2, 3, 4), c(1, 5)),
    target.data = list(t1 / sum(t1), t2 / sum(t2)),
    iter = 1000, tol = 1e-10, print = FALSE
  )
  tabla <- fit$x.hat * sum(t1)
  err1 <- max(abs(apply(tabla, 1:4, sum) - t1))
  err2 <- max(abs(apply(tabla, c(1, 5), sum) - t2))
  if (verboso) {
    cat("IPF: iteraciones", length(fit$evol.stp.crit), "  error máximo T1", signif(err1, 3),
        " T2", signif(err2, 3), "personas\n")
  }
  stopifnot(err1 < 1, err2 < 1)
  tabla
}

# ---------------------------------------------------------------------------
# Prueba de regresión (solo al ejecutar el script, no al hacer source())
# ---------------------------------------------------------------------------
if (sys.nframe() == 0) {
  enc <- readRDS(file.path(dir_multi, "encuestas.rds"))
  sem_cis <- enc |> filter(casa == "CIS")
  tabla_nueva <- raking_prov(sem_cis, alpha = 0.5)
  tabla_vieja <- readRDS(file.path(dir_multi, "tabla_post_prov.rds"))
  stopifnot(identical(dimnames(tabla_nueva), dimnames(tabla_vieja)))
  dif <- max(abs(tabla_nueva - tabla_vieja))
  cat("\nprueba de regresión: diferencia máxima con tabla_post_prov.rds =", signif(dif, 3), "personas\n")
  stopifnot(dif < 1e-3)
  cat("OK: reproduce la tabla actual\n")
}

# Postestratificación y escaños con la cadena completa.
#
# Para cada celda c = (q[, t]) de la tabla (base o ampliada con el tramo), draw
# y escenario de participación e:
#   pi_cal_e = plogis(logit(pi) + delta_e), delta_e tal que
#              sum(N * pi_cal_e) / sum(N) = participación del escenario
#   voto_c   = pi * p_seguro + (1 - pi) * p_dudoso
#   votos_c  = N * pi_cal_e * voto_c
# pi de 10_participacion.R (peso fijo): P(P2 = 10 | celda) entre TODOS los de
# la celda. Hace dos papeles: mezcla seguros y dudosos (sin calibrar) y pesa la
# celda en las urnas (calibrado). Usar pi y no la proporción de seguros entre
# quienes dan candidatura es coherente con el supuesto de que el indeciso vota
# como los decididos de su celda, tramo y seguro/dudoso (decisión de José,
# 12 nov 2026: tres modelos, sin 07_seguros.R). p_seguro y p_dudoso de los
# draws del modelo de voto. Escaños con escanos() (06_escanos.R).
#
# Variables de entorno:
#   FUENTE (falsos, 3582, 3584), MODO (prueba, nuts), IDEOL (1: con tramo),
#   DRAWS (draws usados; 1000), ESCENARIOS (participación; "0.65,0.704,0.75,0.8").
#   El escenario base es 0,704 (CER del 23-J).
# Con FUENTE=falsos compara el escenario base con la verdad (falsos_verdad.rds).
#
# Salidas en datos/:
#   postestrat_<suf>_<MODO>.rds  voto y escaños (52 x D x J) por escenario
#   escanos_<suf>_<MODO>.csv     voto y escaños nacionales por escenario
#
#   IDEOL=1 FUENTE=falsos MODO=nuts Rscript 2026/11/mrp-preelectoral-cis/08_postestrat.R

library(dplyr)
library(readr)
source("2026/11/mrp-preelectoral-cis/00_partidos.R")
source("2026/11/mrp-preelectoral-cis/funciones_mrp.R")
source("2026/11/mrp-preelectoral-cis/06_escanos.R")
reticulate::use_virtualenv("~/.virtualenvs/r-mrp-numpyro", required = TRUE)

dir_datos <- "2026/11/mrp-preelectoral-cis/datos"
fuente <- Sys.getenv("FUENTE", "falsos")
modo <- Sys.getenv("MODO", "nuts")
con_ideol <- Sys.getenv("IDEOL", "0") == "1"
n_draws <- as.integer(Sys.getenv("DRAWS", "1000"))
escenarios <- as.numeric(strsplit(Sys.getenv("ESCENARIOS", "0.65,0.704,0.75,0.8"), ",")[[1]])
base <- 0.704
stopifnot(base %in% escenarios)
suf <- paste0(fuente, if (con_ideol) "_ideol" else "")
# PARTIC=<ruta> usa otra tabla de participación (otra N, mismo pi) y SUF_SAL
# añade un sufijo a las salidas (1 dic 2026, sensibilidad a LAMBDA).
f_partic <- Sys.getenv("PARTIC", file.path(dir_datos, paste0("participacion_", suf, ".rds")))
suf_sal <- Sys.getenv("SUF_SAL", "")

dr <- lee_draws(file.path(dir_datos, paste0("draws_", suf, "_", modo, ".npz")))
lv <- readRDS(file.path(dir_datos, paste0("celdas_", suf, ".rds")))$lv
pob <- readRDS(f_partic) |>
  mutate(across(any_of(c("sexo", "edad", "edu", "rec", "ideol3")), as.character))
stopifnot(!anyNA(pob$pi))
if (con_ideol) pob$ideol3 <- factor(pob$ideol3, levels = c("izq", "centro", "der"))
i <- indices_celdas(pob, lv)
mask <- mascara_29n()
off <- ifelse(mask[pob$prov, ] == 1, 0, -20)

# Participación calibrada por escenario (C x E)
calibra <- function(objetivo) {
  delta <- uniroot(function(x) sum(pob$N * plogis(qlogis(pob$pi) + x)) / sum(pob$N) - objetivo,
                   c(-10, 10), tol = 1e-10)$root
  plogis(qlogis(pob$pi) + delta)
}
pi_cal <- vapply(escenarios, calibra, numeric(nrow(pob)))
cat(sprintf("fuente: %s  modo: %s  ideología: %s  celdas: %d  participación sin calibrar: %.1f%%\n",
            fuente, modo, con_ideol, nrow(pob), 100 * weighted.mean(pob$pi, pob$N)))

D_total <- dim(dr$alpha)[1]
d_sel <- round(seq(1, D_total, length.out = min(n_draws, D_total)))
bloques <- split(d_sel, ceiling(seq_along(d_sel) / 50))
J <- length(partidos_29n)

# Por bloques de draws (arrays D x C x J): para cada escenario, voto por provincia
t0 <- Sys.time()
por_bloque <- lapply(bloques, function(b) {
  pr <- prob_celdas_draws(dr, i, off, b)
  mez <- rep(pob$pi, each = length(b)) * pr$seguro + rep(1 - pob$pi, each = length(b)) * pr$dudoso
  lapply(seq_along(escenarios), function(e) postestratifica(mez, pob$N * pi_cal[, e], pob$prov))
})
une <- function(l) { # lista de arrays 52 x D_b x J -> 52 x D x J
  out <- aperm(array(unlist(lapply(l, aperm, c(1, 3, 2))), c(52, J, length(d_sel))), c(1, 3, 2))
  dimnames(out) <- list(dimnames(l[[1]])[[1]], NULL, partidos_29n)
  out
}
voto <- lapply(seq_along(escenarios), function(e) une(lapply(por_bloque, `[[`, e)))
names(voto) <- format(escenarios)
cat("voto postestratificado en", round(as.numeric(difftime(Sys.time(), t0, units = "secs"))), "s\n")

# Votantes por provincia (para el voto nacional) y escaños, por escenario
votantes_prov <- apply(pi_cal * pob$N, 2, function(w) as.vector(rowsum(w, pob$prov)))
esc <- lapply(voto, escanos)
stopifnot(all(vapply(esc, function(x) all(apply(x, 2, sum) == 350), TRUE)))

resumen <- bind_rows(lapply(seq_along(escenarios), function(e) {
  nac <- 100 * apply(voto[[e]] * votantes_prov[, e], 2:3, sum) / sum(votantes_prov[, e])
  ne <- apply(esc[[e]], 2:3, sum)
  tibble(
    participacion = escenarios[e], partido = partidos_29n,
    voto_media = colMeans(nac), voto_p05 = apply(nac, 2, quantile, 0.05), voto_p95 = apply(nac, 2, quantile, 0.95),
    esc_mediana = apply(ne, 2, median), esc_p05 = apply(ne, 2, quantile, 0.05), esc_p95 = apply(ne, 2, quantile, 0.95),
    p_pp_vox_176 = mean(ne[, "PP"] + ne[, "VOX"] >= 176)
  )
}))
cat("\n== Escenario base (70,4 %): voto (% sobre voto válido con blancos) y escaños ==\n")
print(resumen |> filter(participacion == base) |> select(-participacion, -p_pp_vox_176) |>
        mutate(across(starts_with("voto"), ~ round(.x, 1))), n = 20)
cat("\n== Escaños mediana por escenario de participación ==\n")
print(resumen |> select(participacion, partido, esc_mediana) |>
        tidyr::pivot_wider(names_from = participacion, values_from = esc_mediana) |>
        filter(if_any(-partido, ~ .x > 0)))
cat("\nP(PP + VOX >= 176) por escenario:",
    paste0(format(escenarios), ": ", round(100 * unique(resumen[, c("participacion", "p_pp_vox_176")])$p_pp_vox_176, 1), "%",
           collapse = "  "), "\n")

# Con datos falsos: recuperación del escenario base frente a la verdad
if (fuente == "falsos") {
  verdad <- readRDS(file.path(dir_datos, "falsos_verdad.rds"))
  stopifnot(isTRUE(all.equal(verdad$participacion, base)))
  vb <- voto[[format(base)]]
  vr <- verdad$voto_prov[dimnames(vb)[[1]], partidos_29n]
  est <- apply(vb, c(1, 3), mean)
  q05 <- apply(vb, c(1, 3), quantile, 0.05)
  q95 <- apply(vb, c(1, 3), quantile, 0.95)
  dentro <- mask[as.integer(dimnames(vb)[[1]]), partidos_29n] == 1
  cat(sprintf("\n== Recuperación (base): MAE por provincia %.2f puntos, cobertura del 90 %% = %.1f%%\n",
              100 * mean(abs(est - vr)[dentro]), 100 * mean((vr >= q05 & vr <= q95)[dentro])))
  cob <- colMeans(ifelse(dentro, vr >= q05 & vr <= q95, NA), na.rm = TRUE)
  cat("cobertura por partido (%):\n")
  print(round(100 * cob, 1))
  ev <- escanos(array(vr, c(52, 1, J), list(rownames(vr), NULL, partidos_29n)))
  ve <- colSums(ev[, 1, ])
  rb <- resumen |> filter(participacion == base)
  cat("\nescaños verdaderos dentro de la horquilla p5-p95:\n")
  print(tibble(partido = partidos_29n, verdad = ve, p05 = rb$esc_p05, p95 = rb$esc_p95,
               dentro = ve >= rb$esc_p05 & ve <= rb$esc_p95) |> filter(verdad > 0 | p95 > 0))
}

saveRDS(list(voto = voto, escanos = esc, escenarios = escenarios, d_sel = d_sel),
        file.path(dir_datos, paste0("postestrat_", suf, "_", modo, suf_sal, ".rds")))
write_csv(resumen, file.path(dir_datos, paste0("escanos_", suf, "_", modo, suf_sal, ".csv")))
cat("guardados postestrat_", suf, "_", modo, suf_sal, ".rds y escanos_", suf, "_", modo, suf_sal, ".csv en ", dir_datos, "\n", sep = "")

# ¿Recupera el modelo el voto por provincia de los datos falsos?
#
# Postestratifica los draws del ajuste con los datos falsos (misma tabla y
# mismo 83 % de seguros con que se generaron) y compara con el voto verdadero
# de la población (04_datos_falsos.R). Referencia: el voto directo de la
# muestra en cada provincia (sin modelo ni ponderación).
#
# Métricas por provincia y candidatura, en puntos porcentuales sobre quienes
# dan candidatura:
#   error = estimación − verdad; MAE = media de |error|;
#   cobertura = % de casos con la verdad dentro del intervalo del 90 %.
#
#   MODO=prueba Rscript 2026/11/mrp-preelectoral-cis/05_recupera.R

library(dplyr)
source("2026/11/mrp-preelectoral-cis/00_partidos.R")
source("2026/11/mrp-preelectoral-cis/funciones_mrp.R")
reticulate::use_virtualenv("~/.virtualenvs/r-mrp-numpyro", required = TRUE)

dir_datos <- "2026/11/mrp-preelectoral-cis/datos"
modo <- Sys.getenv("MODO", "prueba")
verdad <- readRDS(file.path(dir_datos, "falsos_verdad.rds"))
falsos <- readRDS(file.path(dir_datos, "falsos_3584.rds"))
lv <- readRDS(file.path(dir_datos, "celdas_falsos.rds"))$lv
dr <- lee_draws(file.path(dir_datos, paste0("draws_falsos_", modo, ".npz")))
cat("draws:", dim(dr$alpha)[1], "  minutos de ajuste:", round(as.numeric(dr$minutos), 1),
    "  divergencias:", sum(dr$diverging), "\n")

tabla <- readRDS("2026/11/mrp-multiencuesta/datos/tabla_post_prov.rds")
pob <- as.data.frame.table(tabla, responseName = "N", stringsAsFactors = FALSE) |>
  filter(N > 1e-6) |>
  mutate(prov = as.integer(prov))
i <- indices_celdas(pob, lv)
m <- mascara_29n()
off <- ifelse(m[pob$prov, ] == 1, 0, -20)

d_sel <- round(seq(1, dim(dr$alpha)[1], length.out = min(100, dim(dr$alpha)[1])))
pr <- prob_celdas_draws(dr, i, off, d_sel)
p_mez <- verdad$p_seguro * pr$seguro + (1 - verdad$p_seguro) * pr$dudoso
est <- postestratifica(p_mez, pob$N, pob$prov) # 52 x D x J

# Tabla larga provincia x partido: verdad, estimación, intervalo, voto directo
J <- length(partidos_29n)
media <- apply(est, c(1, 3), mean)
q05 <- apply(est, c(1, 3), quantile, 0.05)
q95 <- apply(est, c(1, 3), quantile, 0.95)
directo <- prop.table(table(factor(falsos$prov, levels = 1:52), falsos$voto_sim), 1)
res <- data.frame(
  prov = rep(as.integer(rownames(est)), J),
  partido = rep(partidos_29n, each = 52),
  verdad = as.vector(verdad$voto_prov),
  est = as.vector(media),
  q05 = as.vector(q05),
  q95 = as.vector(q95),
  directo = as.vector(directo[rownames(est), partidos_29n])
) |>
  mutate(across(verdad:directo, ~ 100 * .x)) |>
  filter(m[cbind(prov, match(partido, partidos_29n))] == 1)

cat("\n== Recuperación por provincia (puntos porcentuales) ==\n")
resumen <- res |>
  group_by(partido) |>
  summarise(
    provincias = n(),
    MAE_mrp = mean(abs(est - verdad)),
    MAE_directo = mean(abs(directo - verdad)),
    cobertura90 = 100 * mean(verdad >= q05 & verdad <= q95)
  ) |>
  arrange(match(partido, partidos_29n))
print(resumen |> mutate(across(where(is.numeric), ~ round(.x, 2))), n = 20)
cat("\ntotal: MAE MRP", round(mean(abs(res$est - res$verdad)), 2),
    "  MAE directo", round(mean(abs(res$directo - res$verdad)), 2),
    "  cobertura 90 %:", round(100 * mean(res$verdad >= res$q05 & res$verdad <= res$q95), 1), "%\n")

# Nacional
nac <- postestratifica(p_mez, pob$N, rep(1, nrow(pob)))[1, , ]
cat("\n== Nacional (%) ==\n")
print(round(rbind(verdad = 100 * verdad$voto_nac, mrp = 100 * colMeans(nac)), 2))

saveRDS(res, file.path(dir_datos, paste0("recupera_", modo, ".rds")))
cat("guardado", file.path(dir_datos, paste0("recupera_", modo, ".rds")), "\n")

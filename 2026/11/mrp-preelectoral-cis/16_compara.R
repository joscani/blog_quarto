# Compara las versiones del MRP del 3584 con la misma tabla y participación 70,4 %:
# con ideología (base), con ideología y bloques, y sin ideología.
#   Rscript 2026/11/mrp-preelectoral-cis/16_compara.R
suppressMessages({library(dplyr); library(tidyr)})
reticulate::use_virtualenv("~/.virtualenvs/r-mrp-numpyro", required = TRUE)
source("2026/11/mrp-preelectoral-cis/00_partidos.R")
source("2026/11/mrp-preelectoral-cis/funciones_mrp.R")
dir_datos <- "2026/11/mrp-preelectoral-cis/datos"
ver <- tribble(~version, ~suf, ~modo,
  "ideol", "3584_ideol", "nuts", "ideol_bloques", "3584_ideol", "nuts_rl", "sin_ideol", "3584", "nuts")
ver <- ver[file.exists(file.path(dir_datos, paste0("draws_", ver$suf, "_", ver$modo, ".npz"))), ]
res <- bind_rows(Map(function(v, s, m) readr::read_csv(file.path(dir_datos, paste0("escanos_", s, "_", m, ".csv")), show_col_types = FALSE) |>
  filter(participacion == 0.704) |> mutate(version = v), ver$version, ver$suf, ver$modo))
stopifnot(abs(tapply(res$voto_media, res$version, sum) - 100) < 1e-6)
ps <- c("PSOE", "PP", "VOX", "FA", "ERC", "SALF", "OTROS")
cat("== voto medio (%) ==\n"); print(res |> filter(partido %in% ps) |> transmute(version, partido, x = round(voto_media, 1)) |> pivot_wider(names_from = partido, values_from = x))
cat("== escaños: mediana [p5-p95] ==\n"); print(res |> filter(partido %in% ps[1:5]) |> transmute(version, partido, x = sprintf("%g [%g-%g]", esc_mediana, esc_p05, esc_p95)) |> pivot_wider(names_from = partido, values_from = x), width = 120)

# transición por recuerdo (votantes de la población, media posterior)
recs <- c("PP", "PSOE", "VOX", "SUMAR", "ABST", "NO_PODIA")
trans <- bind_rows(Map(function(v, s, m) {
  dr <- lee_draws(file.path(dir_datos, paste0("draws_", s, "_", m, ".npz")))
  lv <- readRDS(file.path(dir_datos, paste0("celdas_", s, ".rds")))$lv
  pob <- readRDS(file.path(dir_datos, paste0("participacion_", s, ".rds"))) |> mutate(across(any_of(c("sexo", "edad", "edu", "rec", "ideol3")), as.character))
  if ("ideol3" %in% names(pob)) pob$ideol3 <- factor(pob$ideol3, levels = c("izq", "centro", "der"))
  i <- indices_celdas(pob, lv)
  off <- ifelse(mascara_29n()[pob$prov, ] == 1, 0, -20)
  del <- uniroot(function(x) sum(pob$N * plogis(qlogis(pob$pi) + x)) / sum(pob$N) - 0.704, c(-10, 10), tol = 1e-10)$root
  w <- pob$N * plogis(qlogis(pob$pi) + del)
  d_sel <- round(seq(1, dim(dr$alpha)[1], length.out = 200))
  pr <- prob_celdas_draws(dr, i, off, d_sel)
  # media de los draws, por celda: mezcla seguro/dudoso
  mez <- colMeans(aperm(array(rep(pob$pi, each = 200), dim(pr$seguro)) * pr$seguro + array(rep(1 - pob$pi, each = 200), dim(pr$seguro)) * pr$dudoso, c(1, 2, 3)), dims = 1)
  colnames(mez) <- partidos_29n
  ag <- rowsum(mez * w, pob$rec) / as.vector(rowsum(w, pob$rec))
  stopifnot(abs(rowSums(ag) - 1) < 1e-6)
  as.data.frame(100 * ag[recs, c("PSOE", "PP", "VOX", "FA")]) |> tibble::rownames_to_column("rec") |> mutate(version = v)
}, ver$version, ver$suf, ver$modo))
cat("== voto por recuerdo del 23-J (% de los votantes de ese recuerdo) ==\n")
print(trans |> mutate(across(where(is.numeric), ~ round(.x, 1))) |> arrange(factor(rec, recs), version), row.names = FALSE)
readr::write_csv(trans, file.path(dir_datos, "compara_transiciones.csv"))

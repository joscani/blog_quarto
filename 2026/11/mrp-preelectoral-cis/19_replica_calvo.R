# Réplica aproximada de la reestimación de Santiago Calvo (X, 23 nov 2026): PESO del CIS x
# ajuste por recuerdo (nacional), voto + simpatía, peso por probabilidad de votar.
# Recuerdo: 3 agrupaciones (partido a partido; PSOE+SUMAR en bloque; y además PP+VOX).
# No replica: la probabilidad de voto a partidos >= 6, el reparto provincial ni los escaños.
#   Rscript 2026/11/mrp-preelectoral-cis/19_replica_calvo.R
suppressMessages({library(dplyr); library(tidyr)})
d <- readRDS("2026/11/mrp-preelectoral-cis/datos/micro_3584.rds")
tg <- readRDS("2026/11/mrp-multiencuesta/datos/targets_prov.rds")$rec_prov |> count(rec = as.character(rec), wt = N, name = "N")
# cuotas sin NO_PODIA, para comparar con las de su nota (37,4 / 9,9 en la muestra; 22,1 / 29,6 reales)
x <- d |> filter(!is.na(rec)) |> mutate(rec = as.character(rec))
m <- x |> filter(rec != "NO_PODIA") |> count(rec, wt = peso) |> mutate(p = 100 * n / sum(n))
t <- tg |> filter(rec != "NO_PODIA") |> mutate(p = 100 * N / sum(N))
cat("PSOE en la muestra", round(m$p[m$rec == "PSOE"], 1), " real", round(t$p[t$rec == "PSOE"], 1),
    "| ABST muestra", round(m$p[m$rec == "ABST"], 1), " real", round(t$p[t$rec == "ABST"], 1), "\n")
agrupa <- list(`partido a partido` = function(r) r,
               `PSOE+SUMAR bloque` = function(r) ifelse(r %in% c("PSOE", "SUMAR"), "IZQ", r),
               `los dos bloques` = function(r) case_when(r %in% c("PSOE", "SUMAR") ~ "IZQ", r %in% c("PP", "VOX") ~ "DER", TRUE ~ r))
res <- bind_rows(lapply(names(agrupa), function(a) {
  g <- agrupa[[a]](x$rec)
  obj <- tapply(tg$N, agrupa[[a]](tg$rec), sum) / sum(tg$N)
  mue <- tapply(x$peso, g, sum) / sum(x$peso)
  w <- x$peso * as.vector(obj[g] / mue[g])
  stopifnot(!anyNA(w), all(abs(tapply(w, g, sum) / sum(w) - obj[names(tapply(w, g, sum))]) < 1e-9))
  bind_rows(lapply(c(sin = 0, con = 1), function(k) {
    ww <- w * if (k == 1) x$prob_voto / 10 else 1
    ok <- !is.na(x$voto_sim) & !is.na(ww)
    v <- tapply(ww[ok], x$voto_sim[ok], sum, default = 0)
    v <- 100 * v / sum(v)
    tibble(recuerdo = a, peso_prob = k == 1, PSOE = v[["PSOE"]], PP = v[["PP"]], VOX = v[["VOX"]],
           FA_y_afines = v[["FA"]] + v[["COMPROMIS"]] + v[["ARA_MES"]] + v[["UPC"]])
  }))
}))
print(res |> mutate(across(where(is.numeric), ~ round(.x, 1))))

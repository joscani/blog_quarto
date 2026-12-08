# ¿Por qué PP -> VOX y SUMAR -> PSOE son mayores en el 3584 que en el 3582?
# Compara: sin ponderar / ponderado, voto directo / voto + simpatía, lector, fecha, mes.
#   Rscript 2026/11/mrp-preelectoral-cis/17_transferencias.R
suppressMessages({library(dplyr); library(tidyr); library(haven)})
source("2026/11/mrp-preelectoral-cis/02_lee_3584.R")
leer <- function(f) {
  cru <- read_sav(f)
  d <- lee_3584(f)
  stopifnot(nrow(d) == nrow(cru))
  fe <- if (all(c("IA_E1_DIA", "IA_E1_MES") %in% names(cru))) as.Date(sprintf("2026-%02d-%02d", as.integer(cru$IA_E1_MES), as.integer(cru$IA_E1_DIA))) else as.Date(NA)
  d$fecha <- fe
  d$intencion_cruda <- as.character(as_factor(cru$INTENCIONG))
  d$part_cruda <- as.character(as_factor(cru$PARTICIPACIONG))
  d$recu_cruda <- as.character(as_factor(cru$RECUVOTOG))
  d
}
a <- list(`3582` = leer("descargas/MD3582/3582.sav"), `3584` = leer("descargas/MD3584/3584.sav"))
tr <- function(d, v, w) {
  d$v <- as.character(d[[v]]); d$w <- w
  d |> filter(rec %in% c("PP", "SUMAR", "VOX", "PSOE"), !is.na(v)) |> group_by(rec) |>
    summarise(n = n(), PSOE = 100 * sum(w * (v == "PSOE")) / sum(w), PP = 100 * sum(w * (v == "PP")) / sum(w),
              VOX = 100 * sum(w * (v == "VOX")) / sum(w), .groups = "drop")
}
out <- bind_rows(lapply(names(a), function(k) bind_rows(
  tr(a[[k]], "voto_sim", 1) |> mutate(est = k, caso = "voto+simp, sin ponderar"),
  tr(a[[k]], "voto_sim", a[[k]]$peso) |> mutate(est = k, caso = "voto+simp, PESO"),
  tr(a[[k]], "voto", 1) |> mutate(est = k, caso = "voto directo, sin ponderar"),
  tr(a[[k]], "voto", a[[k]]$peso) |> mutate(est = k, caso = "voto directo, PESO")
)))
out |> filter(rec %in% c("PP", "SUMAR")) |> mutate(across(where(is.numeric), ~ round(.x, 1))) |> arrange(rec, caso, est) |> as.data.frame() |> print(row.names = FALSE)

d <- a$`3584`
cat("\n3584: fechas con dato:", sum(!is.na(d$fecha)), " rango", format(range(d$fecha, na.rm = TRUE)), "\n")
d |> filter(rec %in% c("PP", "SUMAR"), !is.na(voto_sim), !is.na(fecha)) |>
  mutate(sem = cut(fecha, as.Date(c("2026-10-01", "2026-10-12", "2026-10-19", "2026-10-26", "2026-11-05")))) |>
  group_by(rec, sem) |> summarise(n = n(), PSOE = round(100 * mean(voto_sim == "PSOE"), 1), VOX = round(100 * mean(voto_sim == "VOX"), 1), .groups = "drop") |> as.data.frame() |> print(row.names = FALSE)
cat("\n3582: rango de fechas:", format(range(a$`3582`$fecha, na.rm = TRUE)), "\n")
cat("\nrecuerdo crudo entre los que dicen haber votado (% sin ponderar):\n")
f <- function(z) { t <- table(z$recu_cruda[z$part_cruda == "Votó"]); round(100 * t[c("PP", "PSOE", "VOX", "Sumar")] / sum(t), 1) }
print(rbind(`3582` = f(a$`3582`), `3584` = f(a$`3584`)))
cat("\ntabla cruzada cruda PP: intención (3584, sin ponderar, recuerdo PP)\n")
z <- d[d$rec %in% "PP", ]; print(head(sort(round(100 * prop.table(table(z$intencion_cruda)), 1), decreasing = TRUE), 8))
z <- a$`3582`; z <- z[z$rec %in% "PP", ]; print(head(sort(round(100 * prop.table(table(z$intencion_cruda)), 1), decreasing = TRUE), 8))

# Participación: P(P2 = 10 | celda[, tramo]) con TODA la muestra (dé o no
# candidatura). Pesa las celdas en la postestratificación.
#
# Distinto de 07_seguros.R: allí m = P(seguro | celda, da candidatura) mezcla el
# voto de seguros y dudosos dentro de la celda; aquí pi dice qué parte de la
# celda vota.
#
# En la postestratificación (método "celda" del post III), por escenario e:
#   pi_cal = plogis(logit(pi) + delta_e), con delta_e tal que
#   sum(N * pi_cal) / sum(N) = participación del escenario;
#   votos de la celda = N * pi_cal * [m * p_seguro + (1 - m) * p_dudoso].
# Base: 70,4 % (CER del 23-J, como en mrp-multiencuesta).
#
# Modelo con lme4 (peso fijo, sin incertidumbre); en la versión final, Stan.
#
# Variables de entorno: FUENTE (3582, falsos, 3584), IDEOL (1: tramo como
# predictor y tabla ampliada). Salida: datos/participacion_<FUENTE>[_ideol].rds
# con las celdas de la tabla, N y pi (sin calibrar).
#
#   IDEOL=1 FUENTE=3582 Rscript 2026/11/mrp-preelectoral-cis/10_participacion.R

library(dplyr)
library(lme4)

dir_datos <- "2026/11/mrp-preelectoral-cis/datos"
source("2026/11/mrp-preelectoral-cis/02_lee_3584.R")

fuente <- Sys.getenv("FUENTE", "falsos")
# Tabla base (23 nov 2026): con FUENTE=3584, la del 3584 (01b_tabla_3584.R);
# con falsos y 3582, la de mrp-multiencuesta. TABLA=<ruta> la cambia.
f_tabla <- Sys.getenv("TABLA", if (fuente == "3584") "2026/11/mrp-preelectoral-cis/datos/tabla_post_3584_mn_completo.rds" else "2026/11/mrp-multiencuesta/datos/tabla_post_prov.rds")
cat("tabla base:", f_tabla, "\n")
con_ideol <- Sys.getenv("IDEOL", "0") == "1"
suf <- paste0(fuente, if (con_ideol) "_ideol" else "")
micro <- switch(fuente,
  `3584` = readRDS(file.path(dir_datos, "micro_3584.rds")),
  `3582` = lee_3584("descargas/MD3582/3582.sav"),
  falsos = readRDS(file.path(dir_datos, "falsos_3584.rds"))
)
dat <- micro |>
  filter(!is.na(seg), !is.na(edu), !is.na(rec), !is.na(sexo), !is.na(edad)) |>
  mutate(seguro = as.integer(seg == "seguro"), prov = factor(prov), ccaa = factor(ccaa))
if (con_ideol) dat <- dat |> filter(!is.na(ideol3))
cat("fuente:", fuente, "  entrevistas (toda la muestra):", nrow(dat),
    sprintf("  P2 = 10: %.1f%%\n", 100 * mean(dat$seguro)))

agr <- dat |>
  count(across(all_of(c("prov", "ccaa", "sexo", "edad", "edu", "rec", if (con_ideol) "ideol3"))), seguro) |>
  tidyr::pivot_wider(names_from = seguro, values_from = n, values_fill = 0, names_prefix = "s")
formula <- cbind(s1, s0) ~ sexo + (1 | edad) + (1 | edu) + (1 | rec) + (1 | ccaa) + (1 | prov)
if (con_ideol) formula <- update(formula, . ~ . + (1 | ideol3))
fit <- glmer(formula, data = agr, family = binomial, nAGQ = 0, control = glmerControl(optimizer = "bobyqa"))
print(summary(fit)$varcor)

if (con_ideol) {
  pob <- readRDS(file.path(dir_datos, paste0("tabla_ideol_", fuente, ".rds")))
} else {
  tabla <- readRDS(f_tabla)
  pob <- as.data.frame.table(tabla, responseName = "N", stringsAsFactors = FALSE) |> filter(N > 1e-6)
}
pob <- pob |>
  mutate(
    ccaa = prov_tab$ccaa[match(as.integer(prov), prov_tab$prov)],
    sexo = factor(sexo, levels = levels(dat$sexo))
  )
pob$pi <- predict(fit, newdata = pob, type = "response", allow.new.levels = TRUE)
cat(sprintf("pi en la población (sin calibrar): %.1f%%\n", 100 * weighted.mean(pob$pi, pob$N)))
cat("pi por recuerdo (%):\n")
print(round(100 * tapply(pob$pi * pob$N, pob$rec, sum) / tapply(pob$N, pob$rec, sum), 1))

pob <- pob |>
  mutate(prov = as.integer(prov)) |>
  select(any_of(c("prov", "sexo", "edad", "edu", "rec", "ideol3", "N", "pi")))
saveRDS(pob, file.path(dir_datos, paste0("participacion_", suf, ".rds")))
cat("guardado", file.path(dir_datos, paste0("participacion_", suf, ".rds")), "\n")

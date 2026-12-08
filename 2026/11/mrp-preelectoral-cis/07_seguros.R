# YA NO SE USA (12 nov 2026): la mezcla de seguros y dudosos se hace con pi de
# 10_participacion.R (decisión de José: tres modelos). Se conserva como referencia.
#
# Proporción de seguros (P2 = 10) entre quienes dan candidatura, por celda de
# la tabla de postestratificación.
#
# Decisión de José (12 nov 2026): para los escaños votan seguros y dudosos.
# En cada celda q el voto es la mezcla
#   voto_q = m_q * p_seguro_q + (1 - m_q) * p_dudoso_q,
#   m_q = P(seguro | celda, da candidatura).
# m_q sale de un logit multinivel (lme4) con los mismos predictores que el
# modelo de voto. Se usa la predicción media como peso fijo: su incertidumbre
# no se propaga (como c_mezcla en el post III). Supuesto implícito: quien no da
# candidatura se reparte como quien sí la da en su celda.
#
# Entrada según FUENTE (como 03_celdas.R). Salida: datos/seguros_<FUENTE>[_ideol].rds
# con prov, sexo, edad, edu, rec, [ideol3,] N (población) y m.
#
#   FUENTE=falsos Rscript 2026/11/mrp-preelectoral-cis/07_seguros.R

library(dplyr)
library(lme4)

dir_datos <- "2026/11/mrp-preelectoral-cis/datos"
source("2026/11/mrp-preelectoral-cis/02_lee_3584.R")

fuente <- Sys.getenv("FUENTE", "falsos")
# IDEOL=1: el tramo de ideología entra como predictor y m se calcula para las
# celdas de la tabla ampliada (tabla_ideol_<FUENTE>.rds de 09_ideologia.R).
# P(seguro | q, t): la ideología va antes que seguro/dudoso en la cadena.
con_ideol <- Sys.getenv("IDEOL", "0") == "1"
suf <- paste0(fuente, if (con_ideol) "_ideol" else "")
micro <- switch(fuente,
  `3584` = readRDS(file.path(dir_datos, "micro_3584.rds")),
  `3582` = lee_3584("descargas/MD3582/3582.sav"),
  falsos = readRDS(file.path(dir_datos, "falsos_3584.rds"))
)
dat <- micro |>
  filter(!is.na(voto_sim), !is.na(seg), !is.na(edu), !is.na(rec), !is.na(sexo), !is.na(edad)) |>
  mutate(seguro = as.integer(seg == "seguro"), prov = factor(prov), ccaa = factor(ccaa))
if (con_ideol) {
  cat("sin ideología (NS/NC), fuera del modelo de seguros:", sum(is.na(dat$ideol3)), "\n")
  dat <- dat |> filter(!is.na(ideol3))
}
cat("fuente:", fuente, "  entrevistas con candidatura:", nrow(dat),
    sprintf("  seguros: %.1f%%\n", 100 * mean(dat$seguro)))

# Agregado por celda (binomial): mucho más rápido que entrevista a entrevista
agr <- dat |>
  count(across(all_of(c("prov", "ccaa", "sexo", "edad", "edu", "rec", if (con_ideol) "ideol3"))), seguro) |>
  tidyr::pivot_wider(names_from = seguro, values_from = n, values_fill = 0, names_prefix = "s")
formula <- cbind(s1, s0) ~ sexo + (1 | edad) + (1 | edu) + (1 | rec) + (1 | ccaa) + (1 | prov)
if (con_ideol) formula <- update(formula, . ~ . + (1 | ideol3))
fit <- glmer(
  formula,
  data = agr, family = binomial,
  # nAGQ = 0 y bobyqa: aguanta varianzas a 0 (en los datos falsos m es
  # constante y el ajuste por defecto falla con "Downdated VtV")
  nAGQ = 0, control = glmerControl(optimizer = "bobyqa")
)
print(summary(fit)$varcor)

if (con_ideol) {
  pob <- readRDS(file.path(dir_datos, paste0("tabla_ideol_", fuente, ".rds")))
} else {
  tabla <- readRDS("2026/11/mrp-multiencuesta/datos/tabla_post_prov.rds")
  pob <- as.data.frame.table(tabla, responseName = "N", stringsAsFactors = FALSE) |>
    filter(N > 1e-6)
}
pob <- pob |>
  mutate(
    ccaa = prov_tab$ccaa[match(as.integer(prov), prov_tab$prov)],
    sexo = factor(sexo, levels = levels(dat$sexo))
  )
pob$m <- predict(fit, newdata = pob, type = "response", allow.new.levels = TRUE)
cat(sprintf("m en la población: media ponderada %.3f, rango %.3f-%.3f\n",
            weighted.mean(pob$m, pob$N), min(pob$m), max(pob$m)))

if (con_ideol) {
  cat("m por tramo (media ponderada):\n")
  print(round(tapply(pob$m * pob$N, pob$ideol3, sum) / tapply(pob$N, pob$ideol3, sum), 3))
}
pob <- pob |>
  mutate(prov = as.integer(prov)) |>
  select(any_of(c("prov", "sexo", "edad", "edu", "rec", "ideol3", "N", "m")))
saveRDS(pob, file.path(dir_datos, paste0("seguros_", suf, ".rds")))
cat("guardado", file.path(dir_datos, paste0("seguros_", suf, ".rds")), "\n")

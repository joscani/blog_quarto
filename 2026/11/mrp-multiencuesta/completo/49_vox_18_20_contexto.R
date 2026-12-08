# Predictor de grupo para los de 18-20 (16 nov 2026), prueba en la binomial de VOX.
#
# Los de 18-20 tienen recuerdo NO_PODIA (efecto nacional): no reciben la
# información política de su provincia que el recuerdo da al resto. Se añade,
# solo en sus filas, el voto a VOX de su provincia el 23-J como predictor:
#   m0: vox ~ casa + mes + sexo + edad + edu + rec + (1 | ccaa) + (1 | ccaa:prov)
#   m3: m0 + np:x       np = 1 si 18-20; x = logit(% VOX en la provincia el 23-J),
#                       centrado en la media nacional de las filas de 18-20
# b = coeficiente de np:x. b = 1: heredan del todo el perfil de su provincia; b = 0: nada.
# % VOX: sobre los votos a partido del 23-J (targets_prov.rds, sin ABST ni NO_PODIA).
# Sin provincia (MIC y Ateneo fuera de las uniprovinciales): el de su comunidad.
# Santa Cruz de Tenerife: VOX no se presentó (0 %) -> el de Canarias.
#
#   Rscript 2026/11/mrp-multiencuesta/completo/49_vox_18_20_contexto.R

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
})
options(width = 150)
dir_proy <- here::here("2026/11/mrp-multiencuesta")

prov_ccaa <- readRDS(file.path(dir_proy, "datos/prov_ccaa.rds")) |>
  mutate(prov = as.character(prov), ccaa = as.character(ccaa))
rp <- readRDS(file.path(dir_proy, "datos/targets_prov.rds"))$rec_prov |>
  mutate(prov = as.character(prov), rec = as.character(rec)) |>
  filter(!rec %in% c("ABST", "NO_PODIA")) |>
  left_join(prov_ccaa, by = "prov")
vox_prov <- rp |> summarise(vox = sum(N[rec == "VOX"]), tot = sum(N), .by = c(prov, ccaa))
vox_ccaa <- vox_prov |> summarise(p_ccaa = sum(vox) / sum(tot), .by = ccaa)
vox_prov <- vox_prov |> left_join(vox_ccaa, by = "ccaa") |>
  mutate(p = ifelse(vox > 0, vox / tot, p_ccaa)) # Santa Cruz de Tenerife: el de Canarias
stopifnot(nrow(vox_prov) == 52, all(vox_prov$p > 0), sum(vox_prov$vox == 0) == 1)

d <- readRDS(file.path(dir_proy, "completo/datos/encuestas_completo.rds")) |>
  filter(!is.na(voto_sim), !is.na(edad), !is.na(ccaa), !is.na(sexo), !is.na(edu), !is.na(rec)) |>
  mutate(vox = as.integer(voto_sim == "VOX"), ccaa = as.character(ccaa),
         prov = as.character(prov), np = as.integer(edad == "18-20")) |>
  left_join(vox_prov |> select(prov, p_prov = p), by = "prov") |>
  left_join(vox_ccaa, by = "ccaa") |>
  mutate(p_ctx = coalesce(p_prov, p_ccaa), x = qlogis(p_ctx),
         prov = ifelse(is.na(prov), "sin_prov", prov),
         across(c(casa, mes, sexo, edad, edu, rec), ~ factor(as.character(.x))))
stopifnot(!anyNA(d$x))
x_media <- mean(d$x[d$np == 1])
d$np_x <- d$np * (d$x - x_media)
cat("entrevistas:", nrow(d), "  de 18-20:", sum(d$np), "\n")

f0 <- vox ~ casa + mes + sexo + edad + edu + rec + (1 | ccaa) + (1 | ccaa:prov)
m0 <- glmmTMB::glmmTMB(f0, data = d, family = binomial)
m3 <- glmmTMB::glmmTMB(update(f0, . ~ . + np_x), data = d, family = binomial)
co <- summary(m3)$coefficients$cond["np_x", ]
lrt <- as.numeric(2 * (logLik(m3) - logLik(m0)))
cat("\nb (np:x):", round(co["Estimate"], 2), " ee:", round(co["Std. Error"], 2),
    " IC 95 %: [", round(co["Estimate"] - 1.96 * co["Std. Error"], 2), ",",
    round(co["Estimate"] + 1.96 * co["Std. Error"], 2), "]\n")
cat("razón de verosimilitudes:", round(lrt, 2), " p:", signif(pchisq(lrt, 1, lower.tail = FALSE), 3),
    "  AIC m0:", round(AIC(m0), 1), " m3:", round(AIC(m3), 1), "\n")

# predicción media de los de 18-20 de cada zona (en la muestra), frente al bruto
d$p_m0 <- predict(m0, type = "response")
d$p_m3 <- predict(m3, type = "response")
zonas <- c("País Vasco", "Navarra", "Cataluña", "Galicia", "Murcia", "Castilla-La Mancha", "Madrid", "Andalucía")
res <- d |> filter(np == 1) |>
  mutate(zona = ifelse(ccaa %in% zonas, ccaa, "Resto")) |>
  summarise(n = n(), bruto = 100 * mean(vox), m0 = 100 * mean(p_m0), m3 = 100 * mean(p_m3),
            vox_23j = 100 * mean(p_ctx), .by = zona) |>
  arrange(vox_23j)
stopifnot(abs(sum(d$p_m3) - sum(d$vox)) / sum(d$vox) < 0.01) # el logit con constante reproduce el total
cat("\n== VOX entre los de 18-20 de la muestra: bruto y predicción media (%) ==\n")
print(as.data.frame(res |> mutate(across(where(is.double), ~ round(.x, 1)))), row.names = FALSE)

saveRDS(list(b = co, lrt = lrt, res = res), file.path(dir_proy, "completo/datos/vox_18_20_contexto.rds"))

# ¿El voto a VOX por edad cambia entre comunidades? Prueba rápida (16 nov 2026).
#
# Binomial VOX frente al resto (voto + simpatía), 4 casas, sin ponderar:
#   m0: vox ~ casa + mes + sexo + edad + edu + rec + (1 | ccaa) + (1 | ccaa:prov)
#   m1: m0 + (1 | ccaa:tramo)      tramo: 18-34, 35-64, 65+
# La edad (7 niveles) va fija: su patrón nacional. ccaa:tramo es lo que cada
# comunidad se aparta de ese patrón en cada tramo (en logit).
# Contraste de razón de verosimilitudes: la sd está en el borde (0), así que el
# p-valor es la mitad del de chi-cuadrado con 1 g.l.
#
#   Rscript 2026/11/mrp-multiencuesta/completo/48_vox_tramo_ccaa.R

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
})
options(width = 150)
motor <- Sys.getenv("MOTOR", "lme4") # lme4 o glmmTMB
# PARTIDO (17 nov 2026): partido frente al resto (por defecto VOX).
# TRAMOS=fino: 18-24, 25-34, 35-64, 65+ (por defecto 18-34, 35-64, 65+)
partido <- Sys.getenv("PARTIDO", "VOX")
fino <- Sys.getenv("TRAMOS", "") == "fino"
tramos_lv <- if (fino) c("18-24", "25-34", "35-64", "65+") else c("18-34", "35-64", "65+")
jov_lv <- tramos_lv[1]
stopifnot(motor %in% c("lme4", "glmmTMB"))

d <- readRDS(here::here("2026/11/mrp-multiencuesta/completo/datos/encuestas_completo.rds")) |>
  filter(!is.na(voto_sim), !is.na(edad), !is.na(ccaa), !is.na(sexo), !is.na(edu), !is.na(rec)) |>
  mutate(vox = as.integer(voto_sim == partido),
         tramo = case_when(fino & edad %in% c("18-20", "21-24") ~ "18-24",
                           fino & edad == "25-34" ~ "25-34",
                           edad %in% c("18-20", "21-24", "25-34") ~ "18-34",
                           edad == "65+" ~ "65+", .default = "35-64"),
         ccaa = as.character(ccaa),
         prov = ifelse(is.na(prov), "sin_prov", as.character(prov)), # MIC y Ateneo sin provincia
         across(c(casa, mes, sexo, edad, edu, rec), ~ factor(as.character(.x))))
cat("partido:", partido, "  tramos:", tramos_lv, "  entrevistas:", nrow(d), "  votos:", sum(d$vox), "\n")
stopifnot(sum(d$vox) > 100)
stopifnot(!anyNA(d$tramo))

# SIN_REC=1: sin el recuerdo del 23-J (descriptivo: ¿la variación en bruto es composición?)
sin_rec <- Sys.getenv("SIN_REC", "0") == "1"
f0 <- if (sin_rec) vox ~ casa + mes + sexo + edad + edu + (1 | ccaa) + (1 | ccaa:prov) else
  vox ~ casa + mes + sexo + edad + edu + rec + (1 | ccaa) + (1 | ccaa:prov)
f1 <- update(f0, . ~ . + (1 | ccaa:tramo))
t0 <- Sys.time()
if (motor == "lme4") {
  ctrl <- lme4::glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5))
  m0 <- lme4::glmer(f0, data = d, family = binomial, control = ctrl)
  m1 <- lme4::glmer(f1, data = d, family = binomial, control = ctrl)
  sds <- as.data.frame(lme4::VarCorr(m1))[, c("grp", "sdcor")]
  re <- lme4::ranef(m1, condVar = TRUE)$`ccaa:tramo`
  ee_re <- sqrt(attr(re, "postVar")[1, 1, ])
  re <- tibble(grupo = rownames(re), efecto = re[, 1], ee = ee_re)
} else {
  m0 <- glmmTMB::glmmTMB(f0, data = d, family = binomial)
  m1 <- glmmTMB::glmmTMB(f1, data = d, family = binomial)
  vc <- glmmTMB::VarCorr(m1)$cond
  sds <- tibble(grp = names(vc), sdcor = sapply(vc, function(v) attr(v, "stddev")))
  r <- glmmTMB::ranef(m1, condVar = TRUE)$cond$`ccaa:tramo`
  re <- tibble(grupo = rownames(r), efecto = r[, 1], ee = sqrt(attr(r, "condVar")[1, 1, ]))
}
cat("motor:", motor, "  minutos:", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "\n")

cat("\n== sd de los efectos aleatorios (m1, logit) ==\n")
print(as.data.frame(sds), row.names = FALSE)
lrt <- as.numeric(2 * (logLik(m1) - logLik(m0)))
cat("\nrazón de verosimilitudes m1 frente a m0:", round(lrt, 2),
    "  p (mitad de chi2, 1 g.l.):", signif(0.5 * pchisq(lrt, 1, lower.tail = FALSE), 3), "\n")
cat("AIC m0:", round(AIC(m0), 1), "  m1:", round(AIC(m1), 1), "\n")

re <- re |> separate(grupo, c("ccaa", "tramo"), sep = ":") |>
  mutate(z = efecto / ee)
stopifnot(nrow(re) == 19 * length(tramos_lv), !anyNA(re$efecto))
cat("\n== efecto ccaa:tramo en", jov_lv, "(logit, encogido; ee condicional) ==\n")
jov <- re |> filter(tramo == jov_lv) |> arrange(efecto) |>
  left_join(d |> filter(tramo == jov_lv) |> count(ccaa, name = "n_jov"), by = "ccaa")
print(as.data.frame(jov |> mutate(across(where(is.double), ~ round(.x, 2)))), row.names = FALSE)

f_out <- paste0("2026/11/mrp-multiencuesta/completo/datos/", if (partido == "VOX") "vox" else tolower(partido), "_tramo_ccaa",
                if (fino) "_fino", if (sin_rec) "_sin_rec", ".rds")
saveRDS(list(sds = sds, lrt = lrt, re = re, aic = c(m0 = AIC(m0), m1 = AIC(m1))), here::here(f_out))
cat("guardado:", f_out, "\n")

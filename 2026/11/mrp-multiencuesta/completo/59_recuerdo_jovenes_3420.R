# ¿El exceso de recuerdo del PSOE y la falta de abstención entre los jóvenes que contestan
# encuestas es selección (estable desde 2023) o mal recuerdo (crece con el tiempo)?
# (18 nov 2026, post V). Recuerdo del 23-J por tramo de edad de 2026 (cohortes: al 3420 se
# le suman 3 años, como en 47_cis3420.R) en tres fuentes:
#   1. postelectoral del CIS 3420 (sep 2023), con su PESO;
#   2. encuestas de 2026 (las 4 casas y solo el CIS), sin ponderar, con voto + simpatía;
#   3. la tabla de postestratificación del MRP (c24): la población.
# Si los jóvenes del 3420 ya se desvían de la tabla como los de 2026, es selección de
# quién contesta; si la desviación crece de 2023 a 2026, apunta a mal recuerdo.
#
#   Rscript 2026/11/mrp-multiencuesta/completo/59_recuerdo_jovenes_3420.R

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(haven)
})
options(width = 160)
dir_proy <- here::here("2026/11/mrp-multiencuesta")
dir_datos <- file.path(dir_proy, "datos")
dir_completo <- file.path(dir_proy, "completo", "datos")
source(file.path(dir_proy, "00_partidos.R"))

# ---- 0. El 3420 armonizado ---------------------------------------------------------

actual <- readRDS(file.path(dir_datos, "tabla_post_prov.rds"))
dn <- dimnames(actual)
prov_ccaa <- readRDS(file.path(dir_datos, "prov_ccaa.rds"))
ccaa_fila <- as.character(prov_ccaa$ccaa[match(dn$prov, prov_ccaa$prov)])
edu_cis <- function(nivel) case_when(
  grepl("^Menos de 5|^Educación Primaria|^F.P. Básica|^FP Básica|^Educación secundaria", nivel) ~ "baja",
  grepl("^FP de Grado Medio|^Bachillerato", nivel) ~ "media",
  grepl("^FP de Grado Superior|^Arquitectura|^Diplomatura|^Grado|^Licenciatura|^Máster|^Doctorado|^Títulos propios", nivel) ~ "alta",
  .default = NA_character_)
tramo_edad <- function(edad) cut(edad, c(18, 21, 25, 35, 45, 55, 65, Inf), dn$edad, right = FALSE)

raw <- read_sav(here::here("descargas/MD3420/3420.sav"))
r1 <- as.character(as_factor(raw$RECUERDO1))
c3420 <- tibble(
  prov = as.character(as.integer(raw$PROV)),
  sexo = as.character(as_factor(raw$SEXO)),
  edad_2023 = as.numeric(raw$EDAD),
  edu = edu_cis(as.character(as_factor(raw$NIVELESTENTREV))),
  peso = as.numeric(raw$PESO),
  rec = case_when(r1 == "No votó" ~ "ABST",
                  r1 %in% c("N.C.", "No tenía edad", "No tenía derecho a voto") | is.na(r1) ~ NA_character_,
                  .default = recod_cis_partido(r1, no_validos = c("N.C.", "N.R.", "N.P."), aa = FALSE))
) |>
  mutate(ccaa = ccaa_fila[match(prov, dn$prov)],
         rec = ifelse(!is.na(rec) & !(rec %in% c("ABST", "OTROS")) & !se_presenta(rec, ccaa), "OTROS", rec),
         edad = as.character(tramo_edad(edad_2023 + 3)),
         sexo = ifelse(sexo == "Hombre", "H", ifelse(sexo == "Mujer", "M", NA)))
cat("3420: entrevistas", nrow(c3420), "\n")
print(table(c3420$rec, useNA = "ifany"))
stopifnot(all(na.omit(c3420$rec) %in% dn$rec), all(na.omit(c3420$prov) %in% dn$prov),
          all(na.omit(c3420$sexo) %in% dn$sexo), all(na.omit(c3420$edu) %in% dn$edu),
          !anyNA(c3420$ccaa))
test <- c3420 |> filter(!is.na(rec), !is.na(sexo), !is.na(edu), !is.na(edad)) |> mutate(id = row_number())
cat("con recuerdo, sexo, edad y estudios:", nrow(test), "\n")


# ---- 1. Recuerdo por tramo en cada fuente (% sobre el recuerdo conocido, sin NO_PODIA) ----
grupos <- c("PSOE", "PP", "VOX", "SUMAR", "ABST")
reparte <- function(df, fuente) {
  df |> filter(!is.na(rec), !is.na(edad), rec != "NO_PODIA") |>
    mutate(rec = if_else(rec %in% grupos, rec, "RESTO")) |>
    summarise(w = sum(w), .by = c(edad, rec)) |>
    mutate(pct = 100 * w / sum(w), n_tramo = sum(w), .by = edad) |>
    mutate(fuente = fuente)
}
f1 <- reparte(c3420 |> transmute(edad, rec, w = peso), "3420 (2023)")
n3420 <- c3420 |> filter(!is.na(rec), !is.na(edad)) |> count(edad, name = "n")
enc <- readRDS(file.path(dir_completo, "encuestas_completo.rds")) |> filter(!is.na(voto_sim))
f2 <- reparte(enc |> transmute(edad = as.character(edad), rec = as.character(rec), w = 1), "encuestas 2026")
f2c <- reparte(enc |> filter(casa == "CIS") |> transmute(edad = as.character(edad), rec = as.character(rec), w = 1), "CIS 2026")
tp <- readRDS(file.path(dir_completo, "tabla_post_semilla_mn_lr_c24_numpyro.rds"))
f3 <- reparte(tp |> transmute(edad = as.character(edad), rec = as.character(rec), w = N), "tabla (población)")
todo <- bind_rows(f1, f2, f2c, f3)
stopifnot(all(abs(summarise(todo, s = sum(pct), .by = c(fuente, edad))$s - 100) < 1e-6))
edades <- c("21-24", "25-34", "35-44", "45-54", "55-64", "65+")

for (g in c("PSOE", "ABST", "VOX", "PP")) {
  cat("\n== % que recuerda", g, "por tramo de edad (2026) ==\n")
  todo |> filter(rec == g, edad %in% edades) |> select(edad, fuente, pct) |>
    pivot_wider(names_from = fuente, values_from = pct) |>
    mutate(edad = factor(edad, edades)) |> arrange(edad) |>
    mutate(across(where(is.double), \(v) round(v, 1))) |> as.data.frame() |> print(row.names = FALSE)
}
cat("\nentrevistas del 3420 por tramo:\n"); print(as.data.frame(n3420 |> filter(edad %in% edades)), row.names = FALSE)

# ---- 2. Cociente muestra / población: cuánto sobra o falta de cada recuerdo ----
cat("\n== Cociente encuesta / tabla (1 = como la población) ==\n")
coc <- todo |> filter(edad %in% edades) |> select(edad, rec, fuente, pct) |>
  pivot_wider(names_from = fuente, values_from = pct) |>
  transmute(edad = factor(edad, edades), rec,
            c_3420 = `3420 (2023)` / `tabla (población)`, c_2026 = `encuestas 2026` / `tabla (población)`,
            c_cis2026 = `CIS 2026` / `tabla (población)`) |>
  filter(rec %in% c("PSOE", "ABST", "VOX", "PP")) |> arrange(rec, edad)
print(as.data.frame(mutate(coc, across(where(is.double), \(v) round(v, 2)))), row.names = FALSE)
saveRDS(list(reparto = todo, cociente = coc), file.path(dir_completo, "recuerdo_jovenes_3420.rds"))
cat("\nguardado: completo/datos/recuerdo_jovenes_3420.rds\n")

# Armoniza el preelectoral I de 40dB (29-N, campo 2-4 nov) al formato común.
# Autocontenido: lee el .sav de descargas/ y escribe datos/enc_track10.rds.
# Reutiliza el vocabulario de 00_partidos.R y las reglas de 01_armoniza.R
# (recod_partido_otras, no_validos_40db, edu en 3 niveles, rec del 23-J).
#
# Diferencias del tracking frente a los barómetros de 40dB:
#   - el cuestionario ofrece AA (p2 = 14) pero no Aliança Catalana (va a Otro,
#     como en las casas MIC y Ateneo): en el modelo va con OTROS;
#   - las coaliciones canarias traen etiqueta larga ("Coalición Canaria –
#     Municipalistas Primero Canarias (CCa – 1º CAN)"): hay que reconocerlas;
#   - campo 17-21 nov 2026, n = 2.000 CAWI (tras QC), ponderación `ponde`.
#
#   Rscript 2026/11/mrp-multiencuesta/track10/01_armoniza_track.R

library(dplyr)
library(tidyr)
library(haven)

estudio <- "40dB preelectoral I"
fichero <- here::here(
  "descargas/97_Noviembre_2026_ Preelectoral_I/03_Datos_noviembre_2026_preelectoral_I.sav"
)
dir_sal <- here::here("2026/11/mrp-multiencuesta/pre1/datos")

source(here::here("2026/11/mrp-multiencuesta/00_partidos.R"))

# prov -> ccaa (la tabla del propio CIS 3582, como en producción)
prov_ccaa <- readRDS(here::here(
  "2026/11/mrp-multiencuesta/datos/prov_ccaa.rds"
))

edad_lv <- c("18-20", "21-24", "25-34", "35-44", "45-54", "55-64", "65+")
tramo_edad <- function(edad) {
  cut(
    edad,
    breaks = c(18, 21, 25, 35, 45, 55, 65, Inf),
    labels = edad_lv,
    right = FALSE
  )
}
edu_lv <- c("baja", "media", "alta")

# Copia de recod_partido_otras (01_armoniza.R) con la etiqueta larga de CC
recod_track <- function(x, no_validos) {
  x <- as.character(x)
  out <- case_when(
    x %in% no_validos ~ NA_character_,
    grepl("^PP\\b", x) ~ "PP",
    grepl("^PSOE\\b", x) ~ "PSOE",
    grepl("^Vox$", x) ~ "VOX",
    grepl("^Sumar", x) ~ "SUMAR",
    grepl("^Frente Amplio", x) ~ "SUMAR",
    grepl("Podemos", x) ~ "PODEMOS",
    grepl("^ERC\\b", x) ~ "ERC",
    grepl("Junts", x) ~ "JUNTS",
    grepl("PNV", x) ~ "PNV",
    grepl("Bildu", x) ~ "BILDU",
    grepl("^BNG\\b", x) ~ "BNG",
    grepl("Adelante Andaluc", x) ~ "AA",
    grepl("^Coalición Canaria", x) ~ "CCA",
    grepl("^UPN", x) ~ "UPN",
    is.na(x) ~ NA_character_,
    TRUE ~ "OTROS"
  )
  out
}

no_validos_int <- c(
  "Votaría nulo",
  "No votaría",
  "No lo sé",
  "Prefiero no contestar"
)
no_validos_rec <- c(
  "No voté",
  "No tenía edad para votar",
  "No lo sé",
  "Prefiero no contestar"
)

d <- read_sav(fichero)
cat("n filas:", nrow(d), " n cols:", ncol(d), "\n")

# las etiquetas de las preguntas clave, para el log
etq <- sapply(d, function(x) attr(x, "label") %||% "")
for (v in c("p2", "p3", "p4", "p6", "p7")) {
  cat(v, ":", etq[[v]], "\n")
}

int_txt <- as.character(as_factor(d$p3))
sin_partido <- int_txt %in% c("No lo sé", "No votaría", "Prefiero no contestar")
voto_dir <- recod_track(int_txt, no_validos_int)
voto_simp <- recod_track(
  as_factor(d$p4),
  c("Ninguno", "No lo sé", "Prefiero no contestar")
)

num_0_10 <- function(x) {
  n <- suppressWarnings(as.numeric(sub(
    "^(\\d+).*",
    "\\1",
    as.character(as_factor(x))
  )))
  ifelse(n %in% 0:10, n, NA)
}
rec_txt <- as.character(as_factor(d$p6))
edu_r <- as.character(as_factor(d$educacion_r))

enc <- d |>
  transmute(
    casa = "40dB",
    estudio = estudio,
    mes = "2026-11",
    sexo = as.character(as_factor(sexo)),
    edad_n = as.numeric(edad),
    edu = case_when(
      edu_r == "Segundo grado, primer ciclo y menos" ~ "baja",
      edu_r == "Segundo grado, segundo ciclo" ~ "media",
      grepl("^Tercer grado", edu_r) ~ "alta",
      TRUE ~ NA_character_ # "Otros"
    ),
    # "Segundo grado, segundo ciclo" junta Bachillerato con FP I y II: parte es
    # FP superior (alta) y no se separa (como en el resto de 40dB)
    edu_ambigua = edu_r == "Segundo grado, segundo ciclo",
    prov = as.integer(prov),
    voto = voto_dir,
    voto_sim = ifelse(sin_partido, voto_simp, voto_dir),
    participacion = case_when(
      rec_txt == "No voté" ~ "abst",
      rec_txt == "No tenía edad para votar" ~ "sin_edad",
      rec_txt %in%
        c("No lo sé", "Prefiero no contestar") |
        is.na(rec_txt) ~ NA_character_,
      TRUE ~ "voto"
    ),
    partido_rec = recod_track(rec_txt, no_validos_rec),
    prob_voto = num_0_10(d$p2),
    ideol01 = num_0_10(d$p7) / 10,
    peso = as.numeric(ponde)
  ) |>
  left_join(
    prov_ccaa |> mutate(prov = as.integer(as.character(prov))),
    by = "prov"
  ) |>
  mutate(
    ccaa = factor(ccaa, levels = levels(prov_ccaa$ccaa)),
    sexo = factor(sexo, levels = c("Hombre", "Mujer"), labels = c("H", "M")),
    edad = factor(tramo_edad(edad_n), levels = edad_lv),
    edu = factor(edu, levels = edu_lv)
  )

# Partidos regionales fuera de su comunidad -> OTROS; Podemos en el recuerdo
# del 23-J va dentro de Sumar (regla de producción)
fuera <- function(p, ccaa) !is.na(p) & !se_presenta(p, ccaa)
cat("\n== respuestas fuera de territorio (van a OTROS) ==\n")
print(
  enc |>
    summarise(
      intencion = sum(fuera(voto, ccaa)),
      voto_sim = sum(fuera(voto_sim, ccaa)),
      recuerdo = sum(fuera(partido_rec, ccaa))
    )
)

enc <- enc |>
  mutate(
    voto = ifelse(fuera(voto, ccaa), "OTROS", voto),
    voto_sim = ifelse(fuera(voto_sim, ccaa), "OTROS", voto_sim),
    voto_sim = factor(voto_sim, levels = partidos_lv),
    partido_rec = ifelse(fuera(partido_rec, ccaa), "OTROS", partido_rec),
    partido_rec = ifelse(partido_rec == "AC", "OTROS", partido_rec),
    partido_rec = ifelse(partido_rec == "PODEMOS", "SUMAR", partido_rec),
    voto = factor(voto, levels = partidos_lv),
    # El recuerdo: 18-20 no pudo votar el 23-J (regla del post del CIS)
    rec = case_when(
      edad == "18-20" ~ "NO_PODIA",
      participacion == "abst" ~ "ABST",
      participacion == "voto" ~ partido_rec,
      TRUE ~ NA_character_ # sin edad con 21+, no recuerda, no contesta
    ),
    rec = factor(rec, levels = rec_lv),
    vota_seguro = as.integer(prob_voto == 10)
  ) |>
  select(
    casa,
    estudio,
    mes,
    sexo,
    edad_n,
    edad,
    edu,
    edu_ambigua,
    ccaa,
    prov,
    voto,
    voto_sim,
    rec,
    prob_voto,
    vota_seguro,
    ideol01,
    peso
  )

# ---------------------------------------------------------------------------
# Comprobaciones
# ---------------------------------------------------------------------------
cat("\n== resumen de la armonización ==\n")
print(
  enc |>
    summarise(
      n = n(),
      con_voto = sum(!is.na(voto)),
      con_voto_sim = sum(!is.na(voto_sim)),
      con_rec = sum(!is.na(rec)),
      sin_prov = sum(is.na(prov)),
      sin_edad = sum(is.na(edad_n)),
      edu_ambigua = sum(edu_ambigua, na.rm = TRUE),
      sin_prob = sum(is.na(prob_voto)),
      sin_ideol = sum(is.na(ideol01))
    )
)
cat("\n== voto armonizado ==\n")
print(sort(table(enc$voto), decreasing = TRUE))
cat("\n== recuerdo armonizado ==\n")
print(sort(table(enc$rec), decreasing = TRUE))
cat("\n== edad (años) por tramo ==\n")
print(
  enc |>
    group_by(edad) |>
    summarise(
      n = n(),
      min_edad = min(edad_n),
      max_edad = max(edad_n),
      .groups = "drop"
    )
)
# Chequeos de la regla de edad, sobre el enc antes del select (participacion
# se pierde ahí). Los 21+ que dicen "no tenía edad" quedan fuera del modelo
# (rec NA), igual que en producción
enc_chk <- enc
enc_chk$participacion_chk <- case_when(
  rec_txt == "No voté" ~ "abst",
  rec_txt == "No tenía edad para votar" ~ "sin_edad",
  rec_txt %in%
    c("No lo sé", "Prefiero no contestar") |
    is.na(rec_txt) ~ NA_character_,
  TRUE ~ "voto"
)
cat(
  "\n18-20 que dicen haber votado el 23-J:",
  sum(enc_chk$edad_n <= 20 & enc_chk$participacion_chk == "voto", na.rm = TRUE),
  "\n"
)
cat(
  "21+ que dicen no tener edad:",
  sum(
    enc_chk$edad_n > 20 & enc_chk$participacion_chk == "sin_edad",
    na.rm = TRUE
  ),
  "\n"
)

saveRDS(enc, file.path(dir_sal, "enc_pre1.rds"))
cat("\nguardado", file.path(dir_sal, "enc_pre1.rds"), "\n")

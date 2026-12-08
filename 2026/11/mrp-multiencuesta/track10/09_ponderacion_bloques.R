# Tracking 40dB Día 10: ponderar por recuerdo de voto por BLOQUES
# (propuesta de Kiko Llaneras) frente a ponderar por recuerdo partido a partido.
#
# Variantes (todas parten de `ponde`, la ponderación sociodemográfica de 40dB):
#   A. bruto: solo `ponde` (reproduce la tabla de intención del informe);
#   B. recuerdo por partido: raking a PP, PSOE, VOX, SUMAR, RESTO, ABST,
#      NO_PODIA del 23-J;
#   C. recuerdo por bloques: raking a IZQ = PSOE + SUMAR (Podemos iba dentro
#      de Sumar en 2023), DER = PP + VOX, RESTO, ABST, NO_PODIA.
# En B y C el raking también fija sexo, edad (7 tramos) y CCAA a sus totales
# con `ponde`: así solo cambia el recuerdo, no la sociodemografía de 40dB.
#
# Objetivos del recuerdo: margen `rec` de la tabla de postestratificación de
# producción (datos/tabla_post_prov.rds, censo 18+ y resultados del 23-J).
# Los 90 que no recuerdan o no contestan (rec NA) conservan su peso `ponde`.
#
# Salida: track10/ponderacion_bloques_40db.csv
#
#   Rscript 2026/11/mrp-multiencuesta/track10/09_ponderacion_bloques.R

library(dplyr)
library(tidyr)
library(haven)
library(readr)
library(survey)

dir_proy <- here::here("2026/11/mrp-multiencuesta")

enc <- readRDS(file.path(dir_proy, "track10/datos/enc_track10.rds"))
d <- read_sav(here::here(
  "descargas/107_Tracking_Día10/03_Datos_tracking_dia10.sav"
))
stopifnot(nrow(enc) == nrow(d), all.equal(enc$peso, as.numeric(d$ponde)))

no_validos <- c(
  "Votaría nulo",
  "No votaría",
  "No lo sé",
  "Prefiero no contestar"
)

# bloques de intención: los mismos de 08_consistencia_40db.R (comparables con
# la tabla de estimación publicada)
bloque_int <- function(x) {
  case_when(
    grepl("^PSOE", x) ~ "PSOE",
    grepl("^PP", x) ~ "PP",
    x == "Vox" ~ "VOX",
    grepl("^Frente Amplio", x) |
      grepl("Compromís", x) |
      grepl("Ara Més", x) |
      grepl("Unidad del Pueblo Canario", x) ~ "FA + territoriales izq",
    grepl("SALF", x) ~ "SALF",
    grepl("Podemos", x) ~ "Podemos",
    TRUE ~ "Otro + blanco"
  )
}

rec_partido <- function(r) {
  case_when(
    r %in% c("PP", "PSOE", "VOX", "SUMAR", "ABST", "NO_PODIA") ~ r,
    is.na(r) ~ NA_character_,
    TRUE ~ "RESTO"
  )
}
rec_bloque <- function(r) {
  case_when(
    r %in% c("PSOE", "SUMAR") ~ "IZQ",
    r %in% c("PP", "VOX") ~ "DER",
    r %in% c("ABST", "NO_PODIA") ~ r,
    is.na(r) ~ NA_character_,
    TRUE ~ "RESTO"
  )
}

m <- enc |>
  mutate(
    id = row_number(),
    intencion = as.character(as_factor(d$p2)),
    rec = as.character(rec),
    rec_p = rec_partido(rec),
    rec_b = rec_bloque(rec)
  )
stopifnot(!anyNA(m$sexo), !anyNA(m$edad), !anyNA(m$ccaa), !anyNA(m$peso))

# objetivos de población (proporciones)
tabla <- readRDS(file.path(dir_proy, "datos", "tabla_post_prov.rds"))
rec_pob <- prop.table(apply(tabla, 5, sum))
pob <- tibble(rec = names(rec_pob), p = as.numeric(rec_pob)) |>
  mutate(rec_p = rec_partido(rec), rec_b = rec_bloque(rec))
# raking sobre los que tienen recuerdo; los rec NA conservan `ponde`
con_rec <- m |> filter(!is.na(rec))
tot <- sum(con_rec$peso)

# NO_PODIA es exactamente el tramo 18-20, que ya fija `ponde` (4,07 % frente
# al 4,29 % del censo). Para que los márgenes sean compatibles, NO_PODIA toma
# la cuota de 18-20 de `ponde` y el resto del recuerdo se reescala entre 21+.
stopifnot(all((con_rec$rec == "NO_PODIA") == (con_rec$edad == "18-20")))
p_np <- sum(con_rec$peso[con_rec$edad == "18-20"]) / tot
pob <- pob |>
  mutate(
    p = ifelse(
      rec == "NO_PODIA",
      p_np,
      p / sum(p[rec != "NO_PODIA"]) * (1 - p_np)
    )
  )
obj_p <- pob |> summarise(p = sum(p), .by = rec_p)
obj_b <- pob |> summarise(p = sum(p), .by = rec_b)
stopifnot(abs(sum(obj_p$p) - 1) < 1e-9, abs(sum(obj_b$p) - 1) < 1e-9)
marg_demo <- function(v) {
  con_rec |>
    summarise(Freq = sum(peso), .by = all_of(v)) |>
    as.data.frame()
}
rakea <- function(var_rec, obj) {
  pop_rec <- obj |>
    transmute(!!var_rec := .data[[names(obj)[1]]], Freq = p * tot) |>
    as.data.frame()
  dis <- svydesign(ids = ~1, weights = ~peso, data = con_rec)
  r <- rake(
    dis,
    sample.margins = list(
      ~sexo,
      ~edad,
      ~ccaa,
      as.formula(paste0("~", var_rec))
    ),
    population.margins = list(
      marg_demo("sexo"),
      marg_demo("edad"),
      marg_demo("ccaa"),
      pop_rec
    ),
    control = list(maxit = 200, epsilon = 1e-8)
  )
  tibble(id = con_rec$id, w = weights(r))
}
w_p <- rakea("rec_p", obj_p)
w_b <- rakea("rec_b", obj_b)

m <- m |>
  left_join(w_p |> rename(w_partido = w), by = "id") |>
  left_join(w_b |> rename(w_bloques = w), by = "id") |>
  mutate(
    w_partido = coalesce(w_partido, peso),
    w_bloques = coalesce(w_bloques, peso)
  )

# ---------------------------------------------------------------------------
# Comprobaciones de la ponderación
# ---------------------------------------------------------------------------
marg <- function(w, v) {
  m |>
    filter(!is.na(rec)) |>
    summarise(x = sum(.data[[w]]), .by = all_of(v)) |>
    mutate(x = x / sum(x)) |>
    arrange(.data[[v]])
}
# B reproduce el recuerdo por partido; C el de bloques
chk_p <- marg("w_partido", "rec_p") |> left_join(obj_p, by = "rec_p")
chk_b <- marg("w_bloques", "rec_b") |> left_join(obj_b, by = "rec_b")
stopifnot(max(abs(chk_p$x - chk_p$p)) < 1e-4)
stopifnot(max(abs(chk_b$x - chk_b$p)) < 1e-4)
# la sociodemografía de ponde no cambia
for (v in c("sexo", "edad", "ccaa")) {
  a <- marg("peso", v)
  stopifnot(
    max(abs(a$x - marg("w_partido", v)$x)) < 1e-4,
    max(abs(a$x - marg("w_bloques", v)$x)) < 1e-4
  )
}
stopifnot(abs(sum(m$w_partido) - sum(m$peso)) < 1e-6)
stopifnot(abs(sum(m$w_bloques) - sum(m$peso)) < 1e-6)

cat("== recuerdo en la muestra (ponde) vs objetivo 23-J, % ==\n")
print(
  marg("peso", "rec_p") |>
    left_join(obj_p, by = "rec_p") |>
    transmute(rec_p, muestra = round(100 * x, 1), objetivo = round(100 * p, 1)),
  row.names = FALSE
)
# reparto dentro de los bloques que deja C (B lo fija al 23-J)
cat("\n== C: reparto dentro de cada bloque, % del recuerdo ==\n")
print(
  marg("w_bloques", "rec_p") |>
    left_join(obj_p, by = "rec_p") |>
    transmute(
      rec_p,
      bloques = round(100 * x, 1),
      objetivo_23J = round(100 * p, 1)
    ),
  row.names = FALSE
)

kish <- function(w) sum(w)^2 / sum(w^2)
diag_w <- m |>
  summarise(across(
    c(peso, w_partido, w_bloques),
    list(n_ef = kish, max_rel = ~ max(.x) / mean(.x))
  ))
cat("\n== pesos: n efectivo de Kish y peso máximo / medio ==\n")
print(as.data.frame(round(diag_w, 1)), row.names = FALSE)

# ---------------------------------------------------------------------------
# Intención sobre válidos (definición de 40dB: blanco dentro; fuera nulo,
# no votaría, NS y PNC)
# ---------------------------------------------------------------------------
val <- m |> filter(!intencion %in% no_validos)
est <- val |>
  mutate(b = bloque_int(intencion)) |>
  summarise(across(c(peso, w_partido, w_bloques), sum), .by = b) |>
  mutate(across(c(peso, w_partido, w_bloques), ~ 100 * .x / sum(.x)))
stopifnot(all(abs(colSums(est[, -1]) - 100) < 1e-9))

pub <- tribble(
  ~b                       , ~publicado ,
  "PP"                     , 31.9       ,
  "PSOE"                   , 31.6       ,
  "VOX"                    , 16.9       ,
  "FA + territoriales izq" ,  5.3       ,
  "SALF"                   ,  1.4       ,
  "Podemos"                ,  1.0       ,
  "Otro + blanco"          , 11.9
)
orden <- pub$b
res <- est |>
  left_join(pub, by = "b") |>
  rename(bruto = peso, rec_partido = w_partido, rec_bloques = w_bloques) |>
  arrange(match(b, orden))
res <- bind_rows(
  res,
  res |>
    filter(b %in% c("PP", "VOX")) |>
    summarise(across(where(is.numeric), sum)) |>
    mutate(b = "PP + VOX"),
  res |>
    filter(b %in% c("PSOE", "FA + territoriales izq", "Podemos")) |>
    summarise(across(where(is.numeric), sum)) |>
    mutate(b = "PSOE + FA + terr + Podemos")
) |>
  mutate(across(where(is.numeric), ~ round(.x, 1)))

# el bruto reproduce el de 08_consistencia_40db.R
stopifnot(
  res$bruto[res$b == "PSOE"] == 33.5,
  res$bruto[res$b == "PP"] == 25.8,
  res$bruto[res$b == "VOX"] == 19.3
)

cat("\n== intención sobre válidos, % (tracking d10, n válidos =", nrow(val), ") ==\n")
print(as.data.frame(res), row.names = FALSE)

write_csv(res, file.path(dir_proy, "track10", "ponderacion_bloques_40db.csv"))
cat("\nguardado track10/ponderacion_bloques_40db.csv\n")

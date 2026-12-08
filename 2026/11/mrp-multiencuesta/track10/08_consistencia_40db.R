# Consistencia del método de estimación de 40dB entre el preelectoral I
# (campo 2-4 nov) y el tracking del Día 10 (campo 17-21 nov).
#
# Pregunta: ¿el salto de PSOE en su estimación publicada (29,9 -> 31,6 sobre
# válidos) sale de los datos o de un cambio de método? Si el método es
# estable, el "lift" de cada bloque (estimación publicada - bruto sobre
# válidos) debería parecerse entre las dos encuestas.
#
# Bloques comparables (la agrupación de los dos informes):
#   PP, PSOE, VOX, SALF y Podemos directos;
#   "FA + territoriales izq" = Frente Amplio + Compromís + Ara Més + UPC
#     (el preelectoral los mete en FA, el tracking los separa: 3,6 + 1,7);
#   "Otro + blanco" = el resto (AA, ERC, Junts, PNV, Bildu, BNG, CC, UPN,
#     Teruel, Soria, Otro, blanco).
# AA va a Otro + Blanco: no aparece en ninguna de las dos tablas de estimación.
#
# Sondas de mecanismo (por si alguna reproduce la estimación publicada):
#   E3: peso por la probabilidad declarada de voto (p/10) antes de normalizar;
#   E4: proyección por recuerdo: P(voto | recuerdo) de la muestra x margen de
#       recuerdo de la población (tabla de postestratificación).
#
# Salida: tablas por consola y track10/consistencia_40db.csv
#
#   Rscript 2026/11/mrp-multiencuesta/track10/08_consistencia_40db.R

library(dplyr)
library(tidyr)
library(haven)
library(readr)

dir_proy <- here::here("2026/11/mrp-multiencuesta")

lee <- function(f, v_int, v_prob, v_rec) {
  d <- read_sav(f)
  tibble(
    intencion = as.character(as_factor(d[[v_int]])),
    prob_voto = suppressWarnings(as.numeric(sub(
      "^(\\d+).*",
      "\\1",
      as.character(as_factor(d[[v_prob]]))
    ))),
    recuerdo = as.character(as_factor(d[[v_rec]])),
    ponde = as.numeric(d$ponde)
  ) |>
    mutate(prob_voto = ifelse(prob_voto %in% 0:10, prob_voto, NA))
}

track10 <- lee(
  here::here("descargas/107_Tracking_Día10/03_Datos_tracking_dia10.sav"),
  "p2",
  "p1",
  "p5"
)
pre1 <- lee(
  here::here(
    "descargas/97_Noviembre_2026_ Preelectoral_I/03_Datos_noviembre_2026_preelectoral_I.sav"
  ),
  "p3",
  "p2",
  "p6"
)

# ---------------------------------------------------------------------------
# 1. Validación de la ponderación contra las tablas publicadas
# ---------------------------------------------------------------------------

informe_int_track <- c(
  "PSOE (Partido Socialista Obrero Español)" = 29.3,
  "PP (Partido Popular)" = 22.5,
  "Vox" = 16.9,
  "Frente Amplio" = 3.4,
  "ERC (Esquerra Republicana de Catalunya)" = 3.2,
  "Adelante Andalucía" = 1.6,
  "SALF (Se Acabó la Fiesta)" = 1.4,
  "BNG (Bloque Nacionalista Galego)" = 1.1,
  "JxCAT (Junts per Catalunya)" = 1.0,
  "Podemos" = 0.9,
  "Compromís: Front Valencià (Compromís-EUPV-Podem-ERPV)" = 0.9,
  "EH Bildu (Euskal Herria Bildu)" = 0.8,
  "EAJ – PNV (Euzko Alderdi Jeltzalea – Partido Nacionalista Vasco)" = 0.4,
  "Unidad del Pueblo Canario (NC-BC, Podemos, IU, Sumar)" = 0.4,
  "Coalición Canaria – Municipalistas Primero Canarias (CCa – 1º CAN)" = 0.4,
  "Ara Més – Front Ampli (Ara Més-EU-MS)" = 0.2,
  "UPN-PP (Unión del Pueblo Navarro en coalición con Partido Popular)" = 0.2,
  "Otro" = 0.8,
  "Votaría en blanco" = 1.9,
  "Votaría nulo" = 1.1,
  "No votaría" = 3.2,
  "No lo sé" = 6.2,
  "Prefiero no contestar" = 2.1
)
informe_int_pre1 <- c(
  "PSOE (Partido Socialista Obrero Español)" = 28.7,
  "PP (Partido Popular)" = 20.5,
  "Vox" = 18.0,
  "Frente Amplio" = 3.3,
  "ERC (Esquerra Republicana de Catalunya)" = 3.0,
  "SALF (Se Acabó la Fiesta)" = 2.2,
  "Podemos" = 1.2,
  "Adelante Andalucía" = 1.4,
  "EH Bildu (Euskal Herria Bildu)" = 1.2,
  "Compromís: Front Valencià (Compromís-EUPV-Podem-ERPV)" = 1.2,
  "JxCAT – Junts (Junts per Catalunya – Junts)" = 1.1,
  "BNG (Bloque Nacionalista Galego)" = 0.9,
  "EAJ – PNV (Euzko Alderdi Jeltzalea – Partido Nacionalista Vasco)" = 0.6,
  "Coalición Canaria – Municipalistas Primero Canarias (CCa – 1º CAN)" = 0.4,
  "UPN-PP (Unión del Pueblo Navarro en coalición con Partido Popular)" = 0.1,
  "Unidad del Pueblo Canario (NC-BC, Podemos, IU, Sumar)" = 0.1,
  "Ara Més – Front Ampli (Ara Més-EU-MS)" = 0.0,
  "Otro" = 1.1,
  "Votaría en blanco" = 2.1,
  "Votaría nulo" = 0.8,
  "No votaría" = 3.6,
  "No lo sé" = 6.4,
  "Prefiero no contestar" = 2.1
)

valida <- function(d, informe, etiqueta) {
  bruta <- tapply(d$ponde, d$intencion, sum) |>
    prop.table() *
    100
  comun <- intersect(names(informe), names(bruta))
  dif <- abs(bruta[comun] - informe[comun])
  cat(
    "==",
    etiqueta,
    ": bruto (ponde) vs tabla del informe; dif máx:",
    round(max(dif), 2),
    "pp ==\n"
  )
  invisible(bruta)
}
bruta_track <- valida(track10, informe_int_track, "tracking d10")
bruta_pre1 <- valida(pre1, informe_int_pre1, "preelectoral I")

# ---------------------------------------------------------------------------
# 2. Bloques comparables: bruto sobre válidos, publicado y lift
# ---------------------------------------------------------------------------

bloque <- function(x) {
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
# el recuerdo del preelectoral dice "Sumar"; el del tracking también (23-J)
rec_bloque <- function(x) {
  # a las categorías de rec_lv (las de la tabla de población)
  case_when(
    grepl("^PSOE", x) ~ "PSOE",
    grepl("^PP", x) ~ "PP",
    x == "Vox" ~ "VOX",
    x == "Sumar" ~ "SUMAR",
    grepl("^ERC", x) ~ "ERC",
    grepl("Junts", x) ~ "JUNTS",
    grepl("Bildu", x) ~ "BILDU",
    grepl("PNV", x) ~ "PNV",
    grepl("^BNG", x) ~ "BNG",
    grepl("Coalición Canaria", x) ~ "CCA",
    grepl("^UPN", x) ~ "UPN",
    grepl("No voté", x) ~ "ABST",
    grepl("No tenía edad", x) ~ "NO_PODIA",
    grepl("en blanco", x) ~ "OTROS",
    grepl("nulo", x) ~ "OTROS",
    TRUE ~ "OTROS" # Otro, España Vaciada, CUP, UPL, Nueva Canarias
  )
}

# más simple: calculamos en línea, sin trampas de entorno
# (denominadores: el "voto válido" de 40dB incluye el blanco y excluye
# nulo, no votaría, NS y PNC)
ponde_total_track <- sum(track10$ponde[
  !track10$intencion %in%
    c(
      "Votaría nulo",
      "No votaría",
      "No lo sé",
      "Prefiero no contestar"
    )
])
ponde_total_pre1 <- sum(pre1$ponde[
  !pre1$intencion %in%
    c(
      "Votaría nulo",
      "No votaría",
      "No lo sé",
      "Prefiero no contestar"
    )
])
bv <- function(d, etiqueta, total) {
  d |>
    filter(
      !intencion %in%
        c(
          "Votaría nulo",
          "No votaría",
          "No lo sé",
          "Prefiero no contestar"
        )
    ) |>
    mutate(b = bloque(intencion)) |>
    group_by(b) |>
    summarise(bruto = 100 * sum(ponde) / total, .groups = "drop") |>
    mutate(encuesta = etiqueta)
}

# Estimaciones publicadas (% sobre válidos)
pub_track <- tribble(
  ~b                       , ~publicado ,
  "PP"                     , 31.9       ,
  "PSOE"                   , 31.6       ,
  "VOX"                    , 16.9       ,
  "FA + territoriales izq" ,  5.3       , # 3,6 FA + 1,7 otras izq
  "SALF"                   ,  1.4       ,
  "Podemos"                ,  1.0       ,
  "Otro + blanco"          , 11.9
)
pub_pre1 <- tribble(
  ~b                       , ~publicado ,
  "PP"                     , 31.9       ,
  "PSOE"                   , 29.9       ,
  "VOX"                    , 18.0       ,
  "FA + territoriales izq" ,  5.0       ,
  "SALF"                   ,  2.0       ,
  "Podemos"                ,  1.2       ,
  "Otro + blanco"          , 12.0
)

comp <- bind_rows(
  bv(track10, "tracking d10", ponde_total_track) |>
    left_join(pub_track, by = "b"),
  bv(pre1, "preelectoral I", ponde_total_pre1) |> left_join(pub_pre1, by = "b")
) |>
  mutate(bruto = round(bruto, 1), lift = round(publicado - bruto, 1)) |>
  select(encuesta, b, bruto, publicado, lift) |>
  pivot_wider(
    names_from = encuesta,
    values_from = c(bruto, publicado, lift),
    values_fill = NA
  )

cat("\n== 2. Bloques sobre válidos: bruto (ponde), publicado y lift ==\n")
print(as.data.frame(comp), row.names = FALSE)
cat(
  "\nSi el método es estable, lift_preelectoral ~ lift_tracking por bloque.",
  "\nEl cambio del lift entre encuestas es la evidencia de cambio de método.\n"
)

# ---------------------------------------------------------------------------
# 3. Sondas de mecanismo
# ---------------------------------------------------------------------------

# E3: peso por probabilidad declarada de voto (p/10), sobre válidos
e3 <- function(d, etiqueta, total) {
  d |>
    filter(
      !intencion %in%
        c(
          "Votaría nulo",
          "No votaría",
          "No lo sé",
          "Prefiero no contestar"
        ),
      !is.na(prob_voto)
    ) |>
    mutate(w = ponde * prob_voto / 10, b = bloque(intencion)) |>
    group_by(b) |>
    summarise(est = 100 * sum(w) / sum(.env$total), .groups = "drop") |>
    mutate(encuesta = etiqueta)
}
e3_track <- e3(
  track10,
  "tracking d10",
  sum(
    track10$ponde[
      !track10$intencion %in%
        c(
          "Votaría nulo",
          "No votaría",
          "No lo sé",
          "Prefiero no contestar"
        ) &
        !is.na(track10$prob_voto)
    ]
  )
)
e3_pre1 <- e3(
  pre1,
  "preelectoral I",
  sum(
    pre1$ponde[
      !pre1$intencion %in%
        c(
          "Votaría nulo",
          "No votaría",
          "No lo sé",
          "Prefiero no contestar"
        ) &
        !is.na(pre1$prob_voto)
    ]
  )
)
cat("\n== 3a. E3: ponderando por p/10 (sobre válidos, %) ==\n")
print(
  bind_rows(e3_track, e3_pre1) |>
    pivot_wider(names_from = encuesta, values_from = est) |>
    mutate(across(where(is.numeric), ~ round(.x, 1))),
  row.names = FALSE
)

# E4: proyección por recuerdo: P(voto | recuerdo) de la muestra x margen de
# recuerdo de la población (la de la tabla de postestratificación)
tabla <- readRDS(file.path(dir_proy, "datos", "tabla_post_prov.rds"))
rec_pob <- prop.table(apply(tabla, 5, sum))
e4 <- function(d, etiqueta) {
  d |>
    filter(
      !intencion %in%
        c(
          "Votaría nulo",
          "No votaría",
          "No lo sé",
          "Prefiero no contestar"
        )
    ) |>
    mutate(b = bloque(intencion), r = rec_bloque(recuerdo)) |>
    group_by(r, b) |>
    summarise(p = sum(ponde), .groups = "drop") |>
    group_by(r) |>
    mutate(p = p / sum(p)) |>
    ungroup() |>
    # el recuerdo poblacional solo tiene sentido para las categorías de la
    # muestra; NO_PODIA -> "No tenía edad", ABST -> "No voté"
    mutate(
      r = recode(
        r,
        "No tenía edad" = "No tenía edad",
        "No voté" = "No voté"
      )
    ) |>
    left_join(
      tibble(r = names(rec_pob), w_pob = as.numeric(rec_pob)),
      by = "r"
    ) |>
    filter(!is.na(w_pob), w_pob > 0) |>
    group_by(b) |>
    summarise(est = 100 * sum(p * w_pob), .groups = "drop") |>
    mutate(encuesta = etiqueta)
}
cat(
  "\n== 3b. E4: proyección por recuerdo a la población (sobre válidos, %) ==\n"
)
print(
  bind_rows(e4(track10, "tracking d10"), e4(pre1, "preelectoral I")) |>
    pivot_wider(names_from = encuesta, values_from = est) |>
    mutate(across(where(is.numeric), ~ round(.x, 1))),
  row.names = FALSE
)
cat(
  "\nReferencia publicada: PSOE 31,6 / 29,9; PP 31,9 / 31,9;",
  " VOX 16,9 / 18,0 (tracking / preelectoral)\n"
)

write_csv(comp, file.path(dir_proy, "track10", "consistencia_40db.csv"))
cat("\nguardado track10/consistencia_40db.csv\n")

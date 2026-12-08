# Contraste del MRP del tracking del Día 10 contra lo publicado por 40dB
# (05_Informe_tracking_dia10.pdf, 22-11-2026) y contra el modelo de producción
# del multiencuesta (casa media, estim_separado_nuts).
#
# Tres bloques:
#   1. Validación de la cocina: intención bruta con `ponde` vs. la tabla
#      "Intención de voto" del informe (% sobre población general).
#   2. MRP vs. "Estimación de voto" de 40dB (% sobre votos válidos).
#   3. Escaños: MRP vs. la estimación de escaños de 40dB (bloques y detalle).
# Y la transición recuerdo -> intención, que es lo que 40dB usa para segmentar.
#
# Salidas: tablas por consola y track10/contraste_track10.csv
#
#   Rscript 2026/11/mrp-multiencuesta/track10/06_contraste_track.R

library(dplyr)
library(tidyr)
library(readr)
library(haven)

dir_proy <- here::here("2026/11/mrp-multiencuesta")
dir_track <- file.path(dir_proy, "track10", "datos")

# ---------------------------------------------------------------------------
# 1. Validación: intención bruta ponderada vs. informe
# ---------------------------------------------------------------------------

d <- read_sav(here::here(
  "descargas/107_Tracking_Día10/03_Datos_tracking_dia10.sav"
))
cat_int <- as.character(as_factor(d$p2))
w <- d$ponde
bruta <- tapply(w, cat_int, sum) |> prop.table() * 100

# Tabla "Intención de voto" del informe, p. 17 (% sobre población general)
informe_int <- c(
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
  "Teruel Existe" = 0.0,
  "¡Soria Ya!" = 0.0,
  "Otro" = 0.8,
  "Votaría en blanco" = 1.9,
  "Votaría nulo" = 1.1,
  "No votaría" = 3.2,
  "No lo sé" = 6.2,
  "Prefiero no contestar" = 2.1
)
# Teruel Existe y ¡Soria Ya! pueden no aparecer si no tienen observaciones
todas_cat <- union(names(informe_int), names(bruta))
bruta_todas <- setNames(rep(0, length(todas_cat)), todas_cat)
bruta_todas[names(bruta)] <- bruta[names(bruta)]
stopifnot(setequal(names(bruta_todas), names(informe_int)))
val <- tibble(
  categoria = names(informe_int),
  microdatos = round(bruta_todas[names(informe_int)], 1),
  informe = informe_int
)
cat("\n== 1. Validación: intención bruta (ponde) vs. informe, p. 17 ==\n")
print(as.data.frame(val), row.names = FALSE)
cat(
  "desviación máxima:",
  round(max(abs(val$microdatos - val$informe)), 2),
  "pp\n"
)

# ---------------------------------------------------------------------------
# 2. MRP vs. estimación de voto de 40dB (% sobre votos válidos)
# ---------------------------------------------------------------------------

estim <- readRDS(file.path(dir_track, "estim_nuts_track10.rds"))

# La estimación de 40dB agrupa: Frente Amplio (su SUMAR), Podemos, AA y las
# coaliciones territoriales de izquierda; el resto va a Otro + Blanco. El MRP
# va partido a partido; para comparar se agrupa igual.
agrupa_mrp <- function(x, col) {
  x |>
    mutate(
      grupo = case_when(
        partido == "PP" ~ "PP",
        partido == "PSOE" ~ "PSOE",
        partido == "VOX" ~ "VOX",
        partido == "SUMAR" ~ "Frente Amplio (SUMAR)",
        partido == "PODEMOS" ~ "Podemos",
        partido == "AA" ~ "AA",
        partido %in%
          c(
            "ERC",
            "JUNTS",
            "BILDU",
            "PNV",
            "BNG",
            "CCA",
            "UPN"
          ) ~ "Nacionalistas (MRP)",
        TRUE ~ "Otro + blanco + SALF + territoriales (OTROS)"
      )
    ) |>
    group_by(grupo) |>
    summarise(mrp = sum(.data[[col]]), .groups = "drop")
}

# "Estimación de voto" del informe, p. 6 (% sobre votos válidos)
informe_est <- tribble(
  ~grupo                                         , ~informe ,
  "PP"                                           , 31.9     ,
  "PSOE"                                         , 31.6     ,
  "VOX"                                          , 16.9     ,
  "Frente Amplio (SUMAR)"                        ,  3.6     ,
  "Podemos"                                      ,  1.0     ,
  "AA"                                           , NA       ,
  "Nacionalistas (MRP)"                          , NA       ,
  "Otro + blanco + SALF + territoriales (OTROS)" , 11.9 # incluye SALF 1,4, otras izq 1,7
)

mrp_voto <- agrupa_mrp(estim |> filter(casa == "tracking d10"), "mrp")
mrp_part <- agrupa_mrp(
  estim |> filter(casa == "tracking d10, con participación"),
  "mrp"
)

# Los nacionalistas sí están en la tabla de intención (p. 17), sobre población:
# los paso a válidos con el mismo denominador que usó 40dB
valido <- sum(bruta[c(
  "PSOE (Partido Socialista Obrero Español)",
  "PP (Partido Popular)",
  "Vox",
  "Frente Amplio",
  "ERC (Esquerra Republicana de Catalunya)",
  "Adelante Andalucía",
  "SALF (Se Acabó la Fiesta)",
  "BNG (Bloque Nacionalista Galego)",
  "JxCAT (Junts per Catalunya)",
  "Podemos",
  "Compromís: Front Valencià (Compromís-EUPV-Podem-ERPV)",
  "EH Bildu (Euskal Herria Bildu)",
  "EAJ – PNV (Euzko Alderdi Jeltzalea – Partido Nacionalista Vasco)",
  "Unidad del Pueblo Canario (NC-BC, Podemos, IU, Sumar)",
  "Coalición Canaria – Municipalistas Primero Canarias (CCa – 1º CAN)",
  "Ara Més – Front Ampli (Ara Més-EU-MS)",
  "UPN-PP (Unión del Pueblo Navarro en coalición con Partido Popular)",
  "Teruel Existe",
  "¡Soria Ya!",
  "Otro",
  "Votaría en blanco"
)]) /
  100
nac_valido <- sum(bruta[c(
  "ERC (Esquerra Republicana de Catalunya)",
  "JxCAT (Junts per Catalunya)",
  "EH Bildu (Euskal Herria Bildu)",
  "EAJ – PNV (Euzko Alderdi Jeltzalea – Partido Nacionalista Vasco)",
  "BNG (Bloque Nacionalista Galego)",
  "Coalición Canaria – Municipalistas Primero Canarias (CCa – 1º CAN)",
  "UPN-PP (Unión del Pueblo Navarro en coalición con Partido Popular)"
)]) /
  100 /
  valido *
  100

contraste <- informe_est |>
  left_join(mrp_voto, by = "grupo") |>
  rename(mrp_todo_mundo = mrp) |>
  left_join(
    mrp_part |> rename(mrp_electorado = mrp),
    by = "grupo",
    suffix = c("", "_part")
  ) |>
  mutate(
    informe = case_when(
      grupo == "Nacionalistas (MRP)" ~ nac_valido,
      TRUE ~ informe
    )
  )
cat("\n== 2. MRP vs. estimación de voto de 40dB (p. 6; % votos válidos) ==\n")
print(as.data.frame(contraste), row.names = FALSE)
cat(
  "\nNota: la estimación de 40dB segmenta con el recuerdo y redistribuye NS/NC;",
  "el MRP usa el recuerdo como predictor y calibra la participación al 70,4 %.\n"
)

# ---------------------------------------------------------------------------
# 3. Escaños: MRP vs. informe
# ---------------------------------------------------------------------------

resumen <- read_csv(
  file.path(dir_proy, "track10", "escanos_track10_resumen.csv"),
  show_col_types = FALSE
)
mayorias <- read_csv(
  file.path(dir_proy, "track10", "escanos_track10_mayorias.csv"),
  show_col_types = FALSE
)

cat("\n== 3a. Escaños MRP (media [IC90]) ==\n")
print(
  resumen |>
    transmute(
      partido,
      escanos,
      intervalo = paste0("(", round(q05), "-", round(q95), ")"),
      p_mas_esc = round(p_mas_esc, 2)
    ),
  row.names = FALSE
)
cat("\n== 3b. P(mayorías) MRP ==\n")
print(as.data.frame(mayorias), row.names = FALSE)
cat(
  "\nInforme 40dB (p. 8): bloque 131 (125-136), bloque 125 (119-130),",
  " Otros 32 (31-36).\n"
)

# ---------------------------------------------------------------------------
# 4. Transición recuerdo -> intención (lo que 40dB usa para segmentar)
# ---------------------------------------------------------------------------

enc <- readRDS(file.path(dir_track, "enc_track10.rds"))
trans <- enc |>
  filter(!is.na(rec), !is.na(voto)) |>
  count(rec, voto) |>
  group_by(rec) |>
  mutate(pct = round(100 * n / sum(n), 0)) |>
  select(-n) |>
  pivot_wider(names_from = voto, values_from = pct, values_fill = 0)
cat("\n== 4. Transición recuerdo 23-J -> intención (%, por fila) ==\n")
print(as.data.frame(trans), row.names = FALSE)

# ---------------------------------------------------------------------------
# 5. Comparación con el modelo de producción del multiencuesta (casa media)
# ---------------------------------------------------------------------------

f_prod <- file.path(dir_proy, "datos", "estim_separado_nuts.rds")
if (file.exists(f_prod)) {
  prod <- readRDS(f_prod)
  comparo <- bind_rows(
    prod |>
      filter(casa == "casa media, con participación") |>
      transmute(fuente = "multiencuesta (casa media)", partido, mrp),
    estim |>
      filter(casa == "tracking d10, con participación") |>
      transmute(fuente = "tracking d10", partido, mrp)
  ) |>
    pivot_wider(names_from = fuente, values_from = mrp) |>
    mutate(
      dif = round(
        .data[["tracking d10"]] - .data[["multiencuesta (casa media)"]],
        1
      )
    )
  cat(
    "\n== 5. MRP multiencuesta (casa media, con participación) vs. tracking ==\n"
  )
  print(as.data.frame(comparo), row.names = FALSE)
} else {
  cat(
    "\n(5) No hay estim_separado_nuts.rds en local: está en la release de GitHub\n"
  )
}

write_csv(val, file.path(dir_proy, "track10", "contraste_track10.csv"))
cat("\nguardado track10/contraste_track10.csv\n")

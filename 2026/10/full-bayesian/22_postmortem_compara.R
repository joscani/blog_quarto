# Compara el postmortem nacional del tracker (21_postmortem_nacional.R) con el
# MRP del CIS 3584 y con la estimación publicada del CIS, frente al resultado
# real del 29-N (provisional, El País 30-nov 99,9 % escrutado).
#
# Métodos (todos con corte de encuestas ~23-nov, salvo el CIS publicado):
#   - Tracker: modelo conjunto de encuestas + error del consenso
#     (vivo/conjunto_sim.rds, ya tabulado en vivo/postmortem_nacional.csv).
#   - MRP capa 0: solo la posterior del MRP del 3584 (escanos_3584_nuts.csv,
#     variante sin ideología, participación 70,4 %; las tres variantes difieren
#     en <1 escaño en los grandes, 16_compara.R).
#   - MRP capa 3: la misma posterior + error de encuesta + antelación + shocks
#     provinciales (error_sin_ideol.csv, capa "3 + shocks provinciales").
#   - CIS publicado: la estimación y horquilla del PDF del CIS
#     (cis_publicado_nacional.csv; sin probabilidad, rango min-max).
#
# Mapeo de familias: el SUMAR del tracker y del grupo "Frentes" de El País =
# FA + COMPROMIS + UPC + ARA_MES en el MRP (los cuantiles del grupo se suman
# por familia: aproximación, la correlación entre ellas no es 1). UPN-PP va
# con el PP en las dos comparaciones (así lo hace el tracker con
# upn_pp_juntos y el MRP en el voto del 29-N).
#
# Salidas: vivo/postmortem_compara_{voto,escanos,sucesos}.csv
#   Rscript 2026/10/full-bayesian/22_postmortem_compara.R

suppressMessages({
  library(dplyr)
  library(tidyr)
  library(readr)
})
dir_fb <- here::here("2026/10/full-bayesian")
dir_mrp <- here::here("2026/11/mrp-preelectoral-cis")
vivo <- file.path(dir_fb, "vivo")

# ---- reales (los mismos del 21) ---------------------------------------------------
real_voto <- tribble(
  ~familia  , ~real ,
  "PP"      , 33.0  ,
  "PSOE"    , 28.9  ,
  "VOX"     , 16.1  ,
  "SUMAR"   ,  6.7  , # Frentes de El País
  "PODEMOS" ,  1.6  , # eldiario: 0,3
  "SALF"    ,  0.3
)
real_esc <- tribble(
  ~partido , ~real ,
  "PP"     ,   134 , "PSOE" , 116 , "VOX"   , 52 , "SUMAR"    , 13 , "PODEMOS" , 0 , "SALF" , 0 ,
  "Junts"  ,     5 , "ERC"  ,  11 , "PNV"   ,  3 , "EH Bildu" ,  7 , "BNG"     , 3 , "CC"   , 2 ,
  "AA"     ,     4 , "UPN"  ,   0 , "RESTO" ,  0
)
# el MRP usa otros códigos
map_mrp <- c(JUNTS = "Junts", BILDU = "EH Bildu", CCA = "CC", OTROS = "RESTO")

frentes <- function(tab, col) {
  # suma de FA + COMPROMIS + UPC + ARA_MES (cuantiles por familia: aproximación)
  s <- tab[tab$partido %in% c("FA", "COMPROMIS", "UPC", "ARA_MES"), col]
  sum(s)
}

# ---- voto -------------------------------------------------------------------------
seg <- read_csv(
  file.path(vivo, "postmortem_nacional.csv"),
  show_col_types = FALSE
)
e3584 <- read_csv(
  file.path(dir_mrp, "datos", "escanos_3584_nuts.csv"),
  show_col_types = FALSE
) |>
  filter(abs(participacion - 0.704) < 1e-9)
e3 <- read_csv(
  file.path(dir_mrp, "datos", "error_sin_ideol.csv"),
  show_col_types = FALSE
) |>
  filter(capa == "3 + shocks provinciales")
cis <- read_csv(
  file.path(dir_mrp, "datos", "cis_publicado_nacional.csv"),
  show_col_types = FALSE
)

cv <- bind_rows(lapply(real_voto$familia, function(f) {
  if (f == "SUMAR") {
    m0 <- c(
      voto_p05 = frentes(e3584, "voto_p05"),
      voto_media = frentes(e3584, "voto_media"),
      voto_p95 = frentes(e3584, "voto_p95")
    )
    m3 <- c(
      voto = frentes(e3, "voto"),
      voto_p05 = frentes(e3, "voto_p05"),
      voto_p95 = frentes(e3, "voto_p95")
    )
    cis_f <- sum(cis$estimacion[
      cis$candidatura %in% c("FA", "COMPROMIS", "UPC", "ARA_MES")
    ])
  } else {
    m0 <- as.numeric(e3584[
      e3584$partido == f,
      c("voto_p05", "voto_media", "voto_p95")
    ])
    names(m0) <- c("voto_p05", "voto_media", "voto_p95")
    m3 <- as.numeric(e3[e3$partido == f, c("voto", "voto_p05", "voto_p95")])
    names(m3) <- c("voto", "voto_p05", "voto_p95")
    cis_f <- cis$estimacion[
      cis$candidatura == (if (f == "SUMAR") "Frente Amplio" else f)
    ]
  }
  s <- seg[seg$partido == f, ]
  r <- real_voto$real[real_voto$familia == f]
  tibble(
    familia = f,
    real = r,
    seg_q05 = s$q05,
    seg_q50 = s$q50,
    seg_q95 = s$q95,
    mrp0_q05 = m0["voto_p05"],
    mrp0_q50 = m0["voto_media"],
    mrp0_q95 = m0["voto_p95"],
    mrp3_q05 = m3["voto_p05"],
    mrp3_q50 = m3["voto"],
    mrp3_q95 = m3["voto_p95"],
    cis = cis_f,
    seg_err = r - s$q50,
    mrp0_err = r - m0["voto_media"],
    mrp3_err = r - m3["voto"],
    cis_err = r - cis_f
  )
}))
cat("== VOTO: real y pronóstico por método (% sobre válidos) ==\n")
cat("columnas: q05-q50-q95\n\n")
print(
  cv |>
    transmute(
      familia,
      real,
      tracker = sprintf("%.1f-%.1f-%.1f", seg_q05, seg_q50, seg_q95),
      mrp0 = sprintf("%.1f-%.1f-%.1f", mrp0_q05, mrp0_q50, mrp0_q95),
      mrp3 = sprintf("%.1f-%.1f-%.1f", mrp3_q05, mrp3_q50, mrp3_q95),
      cis = sprintf("%.1f", cis)
    ) |>
    as.data.frame(),
  row.names = FALSE
)
cat("\n== error (real - mediana del pronóstico) ==\n")
print(
  cv |>
    transmute(
      familia,
      real,
      tracker = seg_err,
      mrp0 = mrp0_err,
      mrp3 = mrp3_err,
      cis = cis_err
    ) |>
    mutate(across(where(is.numeric), ~ round(.x, 1))) |>
    as.data.frame(),
  row.names = FALSE
)
cat(
  "\nEMA de voto (pp): tracker",
  sprintf("%.2f", mean(abs(cv$seg_err))),
  "| MRP cap0",
  sprintf("%.2f", mean(abs(cv$mrp0_err))),
  "| MRP cap3",
  sprintf("%.2f", mean(abs(cv$mrp3_err))),
  "| CIS publicado",
  sprintf("%.2f", mean(abs(cv$cis_err))),
  "\n"
)
write_csv(cv, file.path(vivo, "postmortem_compara_voto.csv"))

# ---- escaños ----------------------------------------------------------------------
ce <- read_csv(
  file.path(vivo, "postmortem_nacional_escanos.csv"),
  show_col_types = FALSE
)
ce3 <- read_csv(
  file.path(dir_mrp, "datos", "error_sin_ideol.csv"),
  show_col_types = FALSE
) |>
  filter(capa == "3 + shocks provinciales")
# el 3584 y el error comparten códigos MRP
cods <- setNames(
  c(
    "PP",
    "PSOE",
    "VOX",
    "SUMAR",
    "PODEMOS",
    "SALF",
    "Junts",
    "ERC",
    "PNV",
    "EH Bildu",
    "BNG",
    "CC",
    "AA",
    "UPN",
    "RESTO"
  ),
  c(
    "PP",
    "PSOE",
    "VOX",
    "FA",
    "PODEMOS",
    "SALF",
    "JUNTS",
    "ERC",
    "PNV",
    "BILDU",
    "BNG",
    "CCA",
    "AA",
    "UPN",
    "OTROS"
  )
)

ceq <- bind_rows(lapply(names(cods), function(m) {
  f <- cods[m]
  if (f == "SUMAR") {
    m0 <- c(
      esc_mediana = frentes(e3584, "esc_mediana"),
      esc_p05 = frentes(e3584, "esc_p05"),
      esc_p95 = frentes(e3584, "esc_p95")
    )
    m3 <- c(
      esc_med = frentes(ce3, "esc_med"),
      esc_p05 = frentes(ce3, "esc_p05"),
      esc_p95 = frentes(ce3, "esc_p95")
    )
    cis_e <- c(
      min = sum(
        cis$escanos_min[
          cis$candidatura %in% c("FA", "COMPROMIS", "UPC", "ARA_MES")
        ],
        na.rm = TRUE
      ),
      max = sum(
        cis$escanos_max[
          cis$candidatura %in% c("FA", "COMPROMIS", "UPC", "ARA_MES")
        ],
        na.rm = TRUE
      )
    )
  } else {
    m0 <- as.numeric(e3584[
      e3584$partido == m,
      c("esc_mediana", "esc_p05", "esc_p95")
    ])
    m3 <- as.numeric(ce3[ce3$partido == m, c("esc_med", "esc_p05", "esc_p95")])
    if (length(m0) == 0) {
      m0 <- c(esc_mediana = NA, esc_p05 = NA, esc_p95 = NA)
    } # UPN: va con el PP en el MRP
    if (length(m3) == 0) {
      m3 <- c(esc_med = NA, esc_p05 = NA, esc_p95 = NA)
    }
    names(m0) <- c("esc_mediana", "esc_p05", "esc_p95")
    names(m3) <- c("esc_med", "esc_p05", "esc_p95")
    cand <- cis$candidatura[
      cis$candidatura == f | (f == "PODEMOS" & cis$candidatura == "ERC-PODEMOS")
    ]
    cis_e <- c(
      min = cis$escanos_min[cis$candidatura == cand][1],
      max = cis$escanos_max[cis$candidatura == cand][1]
    )
  }
  r <- real_esc$real[real_esc$partido == f]
  tibble(
    partido = f,
    real = r,
    seg = sprintf(
      "%g [%g-%g]",
      ce$q50[ce$partido == f],
      ce$q05[ce$partido == f],
      ce$q95[ce$partido == f]
    ),
    mrp0 = sprintf(
      "%g [%g-%g]",
      m0["esc_mediana"],
      m0["esc_p05"],
      m0["esc_p95"]
    ),
    mrp3 = sprintf("%g [%g-%g]", m3["esc_med"], m3["esc_p05"], m3["esc_p95"]),
    cis = if (is.na(cis_e["min"])) {
      "-"
    } else {
      sprintf("%g-%g", cis_e["min"], cis_e["max"])
    },
    seg_fuera = !ce$dentro90[ce$partido == f],
    mrp0_fuera = if (is.na(m0["esc_p05"])) {
      NA
    } else {
      (r < m0["esc_p05"] || r > m0["esc_p95"])
    },
    mrp3_fuera = if (is.na(m3["esc_p05"])) {
      NA
    } else {
      (r < m3["esc_p05"] || r > m3["esc_p95"])
    },
    cis_fuera = !is.na(cis_e["min"]) && (r < cis_e["min"] || r > cis_e["max"])
  )
}))
cat(
  "\n== ESCAÑOS: real y horquillas por método (mediana [p5-p95] o min-max) ==\n"
)
print(
  ceq |>
    transmute(partido, real, tracker = seg, mrp0, mrp3, cis) |>
    as.data.frame(),
  row.names = FALSE
)
cat(
  "\nFuera del IC90/rango: tracker",
  sum(ceq$seg_fuera),
  "| MRP cap0",
  sum(ceq$mrp0_fuera, na.rm = TRUE),
  "| MRP cap3",
  sum(ceq$mrp3_fuera, na.rm = TRUE),
  "| CIS publicado",
  sum(ceq$cis_fuera),
  "(de",
  nrow(ceq),
  "familias con real conocido)\n"
)
# EMA escaños por método
ema <- sapply(list(seg = ce, mrp0 = e3584, mrp3 = ce3), function(t) {
  col_med <- if ("esc_med" %in% names(t)) {
    "esc_med"
  } else if ("q50" %in% names(t)) {
    "q50"
  } else {
    "esc_mediana"
  }
  q <- sapply(ceq$partido, function(f) {
    if (f == "SUMAR") {
      frentes(
        t,
        if ("esc_med" %in% names(t)) {
          "esc_med"
        } else if ("esc_mediana" %in% names(t)) {
          "esc_mediana"
        } else {
          "q50"
        }
      )
    } else {
      j <- match(
        if (f %in% map_mrp) names(map_mrp)[map_mrp == f] else f,
        t$partido
      )
      if (is.na(j)) {
        NA
      } else {
        t[[col_med]][j]
      }
    }
  })
  mean(abs(ceq$real - q), na.rm = TRUE)
})
cat(
  "EMA de escaños: tracker",
  sprintf("%.1f", ema["seg"]),
  "| MRP cap0",
  sprintf("%.1f", ema["mrp0"]),
  "| MRP cap3",
  sprintf("%.1f", ema["mrp3"]),
  "\n"
)
write_csv(ceq, file.path(vivo, "postmortem_compara_escanos.csv"))

# ---- sucesos ----------------------------------------------------------------------
may_mrp <- read_csv(
  file.path(dir_mrp, "datos", "error_sin_ideol_mayorias.csv"),
  show_col_types = FALSE
)
may_seg <- read_csv(
  file.path(vivo, "conjunto_mayorias.csv"),
  show_col_types = FALSE
)
sucesos <- tribble(
  ~suceso            , ~ocurrio ,
  "PP solo >= 176"   , FALSE    ,
  "PP + VOX >= 176"  , TRUE     ,
  "izquierda >= 176" , FALSE
)
p_seg <- may_seg$prob[match(
  c("PP solo >= 176", "PP + VOX >= 176", "izquierda >= 176"),
  may_seg$escenario
)]
p_mrp3 <- may_mrp$p_ppvox_176[may_mrp$capa == "3 + shocks provinciales"]
p_mrp0 <- may_mrp$p_ppvox_176[may_mrp$capa == "0 MRP"]
mas_esc0 <- may_mrp$p_pp_mas_esc[may_mrp$capa == "0 MRP"]
mas_esc3 <- may_mrp$p_pp_mas_esc[may_mrp$capa == "3 + shocks provinciales"]
sim_d <- readRDS(file.path(vivo, "conjunto_sim.rds"))$draws
mas_esc_seg <- mean(sim_d$PP > sim_d$PSOE)
sucesos$p_tracker <- p_seg
sucesos$p_mrp0 <- c(NA, p_mrp0, NA)
sucesos$p_mrp3 <- c(NA, p_mrp3, NA)
sucesos$comentario <- c(
  "",
  "MRP cap0: 1,00 (error muestral solo; no usar)",
  "P(PP > PSOE en escaños): tracker 64,5 %, MRP cap0 6,5 %, MRP cap3 43,3 %"
)
cat("\n== SUCESOS ==\n")
print(
  sucesos |>
    transmute(
      suceso,
      tracker = round(p_tracker, 3),
      mrp0 = ifelse(is.na(p_mrp0), "-", sprintf("%.3f", p_mrp0)),
      mrp3 = ifelse(is.na(p_mrp3), "-", sprintf("%.3f", p_mrp3)),
      ocurrio,
      comentario
    ),
  n = Inf,
  width = 150
)
cat(sprintf(
  "\nP(PP > PSOE en escaños): tracker %.1f %% | MRP cap0 %.1f %% | MRP cap3 %.1f %% (ocurrió)\n",
  100 * mas_esc_seg,
  100 * mas_esc0,
  100 * mas_esc3
))
write_csv(sucesos, file.path(vivo, "postmortem_compara_sucesos.csv"))
cat(
  "\nguardados vivo/postmortem_compara_{voto,escanos,sucesos}.csv\n",
  sep = ""
)

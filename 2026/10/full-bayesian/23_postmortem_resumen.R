# Resumen del postmortem 29-N en tablas gt: el tracker (full bayesian), los dos
# MRP (CIS 3584 y multiencuesta) y la estimación publicada del CIS, frente al
# resultado real provisional (El País, 99,9 % escrutado, 30-nov; escaños de
# eldiario.es; UPN-PP dentro del PP).
#
# Métodos y corte de encuestas:
#   - Tracker: modelo conjunto + error del consenso (conjunto_sim.rds, 23-nov).
#   - MRP CIS 3584: posterior del MRP + capa de error de encuesta
#     (error_sin_ideol.csv, capa "3 + shocks provinciales", 23-nov).
#   - MRP multiencuesta: posterior del MRP de varias casas (29-oct), SIN capa
#     de error de encuesta (horquillas más estrechas por diseño).
#   - CIS publicado: estimación y rango min-max del PDF (12-nov).
#
# Convenciones: el grupo SUMAR son los "Frentes" de El País (FA + Compromís +
# UPC + Ara Més; en las tablas, cuantiles sumados por familia); UPN va con el
# PP; los % son sobre válidos. En rojo suave, el real fuera de la horquilla.
# Los EMA de voto se calculan sobre las 5 familias que separa el multiencuesta
# (PP, PSOE, VOX, SUMAR, PODEMOS); los de escaños, sobre 12 comunes (sin SALF
# ni RESTO). Los reales son provisionales: el escrutinio definitivo cierra el
# 4-7 dic y CC o la partición PP/UPN-PP pueden moverse.
#
# Salidas: vivo/postmortem_resumen_{voto,escanos,resumen}.html
#   Rscript 2026/10/full-bayesian/23_postmortem_resumen.R

suppressMessages({
  library(dplyr)
  library(tidyr)
  library(readr)
  library(gt)
})
dir_fb <- here::here("2026/10/full-bayesian")
dir_mrp <- here::here("2026/11/mrp-preelectoral-cis")
dir_me <- here::here("2026/11/mrp-multiencuesta")
vivo <- file.path(dir_fb, "vivo")

num_es <- function(x) sub("\\.", ",", sprintf("%.1f", x))
rango_es <- function(q05, q50, q95, decimales = TRUE) {
  f <- if (decimales) {
    num_es
  } else {
    function(x) sub("\\.", ",", sprintf("%d", round(x)))
  }
  sprintf("%s [%s–%s]", f(q50), f(q05), f(q95))
}

# ---- reales ----------------------------------------------------------------------
real_voto <- tribble(
  ~familia  , ~real ,
  "PP"      , 33.0  ,
  "PSOE"    , 28.9  ,
  "VOX"     , 16.1  ,
  "SUMAR"   ,  6.7  ,
  "PODEMOS" ,  1.6  ,
  "SALF"    ,  0.3
)
real_esc <- tribble(
  ~familia , ~real ,
  "PSOE"   ,   116 , "PP"    , 134 , "VOX"      , 52 , "SUMAR" , 13 , "PODEMOS" , 0 , "SALF" , 0 ,
  "ERC"    ,    11 , "Junts" ,   5 , "EH Bildu" ,  7 , "PNV"   ,  3 , "BNG"     , 3 , "CC"   , 2 , "AA" , 4 ,
  "UPN"    ,     0 , "RESTO" ,   0
)

fam_fila <- c(
  "PSOE",
  "PP",
  "VOX",
  "SUMAR",
  "PODEMOS",
  "SALF",
  "ERC",
  "Junts",
  "EH Bildu",
  "PNV",
  "BNG",
  "CC",
  "AA"
)

# ---- método 1: tracker -------------------------------------------------------------
tr_v <- read_csv(
  file.path(vivo, "postmortem_nacional.csv"),
  show_col_types = FALSE
) |>
  transmute(familia = partido, q05, q50, q95)
tr_e <- read_csv(
  file.path(vivo, "postmortem_nacional_escanos.csv"),
  show_col_types = FALSE
) |>
  transmute(familia = partido, q05, q50, q95)

# ---- método 2: MRP CIS 3584 con capa de error --------------------------------------
e3 <- read_csv(
  file.path(dir_mrp, "datos", "error_sin_ideol.csv"),
  show_col_types = FALSE
) |>
  filter(capa == "3 + shocks provinciales")
cod_mrp <- c(JUNTS = "Junts", BILDU = "EH Bildu", CCA = "CC", OTROS = "RESTO")
mrp_a_fam <- function(tab, cols) {
  bind_rows(lapply(setdiff(tab$partido, "OTROS"), function(m) {
    f <- if (m %in% names(cod_mrp)) cod_mrp[[m]] else m
    v <- as.numeric(tab[tab$partido == m, cols])
    tibble(familia = f, q05 = v[1], q50 = v[2], q95 = v[3])
  }))
}
me_v <- mrp_a_fam(e3, c("voto_p05", "voto", "voto_p95"))
me_e <- mrp_a_fam(e3, c("esc_p05", "esc_med", "esc_p95"))
# el grupo SUMAR (Frentes) del 3584: FA + COMPROMIS + UPC + ARA_MES
sumar3584 <- function(tab, cols) {
  s <- tab[tab$partido %in% c("FA", "COMPROMIS", "UPC", "ARA_MES"), cols]
  tibble(
    familia = "SUMAR",
    q05 = sum(s[[1]]),
    q50 = sum(s[[2]]),
    q95 = sum(s[[3]])
  )
}
me_v <- bind_rows(
  me_v |> filter(familia != "FA"),
  sumar3584(e3, c("voto_p05", "voto", "voto_p95"))
)
me_e <- bind_rows(
  me_e |> filter(familia != "FA"),
  sumar3584(e3, c("esc_p05", "esc_med", "esc_p95"))
)

# ---- método 3: MRP multiencuesta ----------------------------------------------------
em <- readRDS(file.path(dir_me, "datos", "estim_escanos_mrp.rds"))
v_nac <- apply(em$votos, 1, function(v) 100 * colSums(v) / sum(colSums(v))) # familia x draw
mu_v <- bind_rows(lapply(dimnames(em$votos)[[3]], function(f) {
  s <- v_nac[f, ]
  tibble(
    familia = f,
    q05 = unname(quantile(s, .05)),
    q50 = unname(median(s)),
    q95 = unname(quantile(s, .95))
  )
})) |>
  mutate(
    familia = recode(familia, JUNTS = "Junts", BILDU = "EH Bildu", CCA = "CC")
  )
mu_e <- em$resumen |>
  as.data.frame() |>
  transmute(familia = as.character(partido), q05, q50 = mediana, q95) |>
  mutate(
    familia = recode(familia, JUNTS = "Junts", BILDU = "EH Bildu", CCA = "CC")
  )

# ---- método 4: CIS publicado --------------------------------------------------------
cis <- read_csv(
  file.path(dir_mrp, "datos", "cis_publicado_nacional.csv"),
  show_col_types = FALSE
)
ci_v <- tribble(
  ~familia  , ~q50                                                                             ,
  "PP"      , cis$estimacion[cis$candidatura == "PP"]                                          ,
  "PSOE"    , cis$estimacion[cis$candidatura == "PSOE"]                                        ,
  "VOX"     , cis$estimacion[cis$candidatura == "VOX"]                                         ,
  "SUMAR"   , sum(cis$estimacion[cis$candidatura %in% c("FA", "COMPROMIS", "UPC", "ARA_MES")]) ,
  "PODEMOS" , cis$estimacion[cis$candidatura == "PODEMOS"]                                     ,
  "SALF"    , cis$estimacion[cis$candidatura == "SALF"]
)
cis_map <- tribble(
  ~familia   , ~cands                     ,
  "PP"       , "PP"                       ,
  "PSOE"     , "PSOE"                     ,
  "VOX"      , "VOX"                      ,
  "SUMAR"    , "FA|COMPROMIS|UPC|ARA_MES" ,
  "ERC"      , "ERC-PODEMOS"              ,
  "Junts"    , "JUNTS"                    ,
  "EH Bildu" , "BILDU"                    ,
  "PNV"      , "PNV"                      ,
  "BNG"      , "BNG"                      ,
  "AA"       , "AA"
)
ci_e <- bind_rows(lapply(seq_len(nrow(cis_map)), function(i) {
  cand <- strsplit(cis_map$cands[i], "|", fixed = TRUE)[[1]]
  tibble(
    familia = cis_map$familia[i],
    q05 = sum(cis$escanos_min[cis$candidatura %in% cand], na.rm = TRUE),
    q50 = NA_real_,
    q95 = sum(cis$escanos_max[cis$candidatura %in% cand], na.rm = TRUE)
  )
}))

# ---- tablas de datos ------------------------------------------------------------------
metodos <- c("tracker", "mrp3584", "multi", "cis")
metodos_v <- list(tracker = tr_v, mrp3584 = me_v, multi = mu_v, cis = ci_v)
metodos_e <- list(tracker = tr_e, mrp3584 = me_e, multi = mu_e, cis = ci_e)

larga <- function(lista, reales, filas) {
  bind_rows(lapply(names(lista), function(m) {
    lista[[m]] |> mutate(metodo = m)
  })) |>
    filter(familia %in% filas) |>
    left_join(reales, by = "familia") |>
    mutate(
      fuera = real < q05 | real > q95,
      fuera = ifelse(is.na(q05) & is.na(q50), NA, fuera),
      texto = ifelse(
        is.na(q05) & is.na(q50),
        "—",
        ifelse(is.na(q50), num_es(q50), rango_es(q05, q50, q95))
      )
    )
}
tv <- larga(metodos_v, real_voto, real_voto$familia)
te <- larga(metodos_e, real_esc, fam_fila) |>
  mutate(
    texto = case_when(
      is.na(q05) & is.na(q50) & is.na(q95) ~ "—",
      is.na(q50) ~ sprintf(
        "%s–%s",
        sub("\\.", ",", sprintf("%d", round(q05))),
        sub("\\.", ",", sprintf("%d", round(q95)))
      ),
      TRUE ~ rango_es(q05, q50, q95, decimales = FALSE)
    )
  )

ancho <- c(
  tracker = "Tracker (23-nov)",
  mrp3584 = "MRP CIS 3584 + error (23-nov)",
  multi = "MRP multiencuesta (29-oct)",
  cis = "CIS publicado"
)

# ---- gt: voto -------------------------------------------------------------------------
anchos_v <- tv |>
  select(familia, metodo, texto, fuera) |>
  pivot_wider(
    names_from = metodo,
    values_from = c(texto, fuera),
    names_glue = "{metodo}_{.value}"
  ) |>
  left_join(
    real_voto |> transmute(familia, real_txt = num_es(real)),
    by = "familia"
  ) |>
  select(
    familia,
    real_txt,
    all_of(paste0(metodos, "_texto")),
    all_of(paste0(metodos, "_fuera"))
  )

pinta <- function(g, met) {
  bandera <- rlang::sym(paste0(met, "_fuera"))
  g |>
    tab_style(
      style = cell_fill(color = "#FDECEA"),
      locations = cells_body(
        columns = dplyr::all_of(paste0(met, "_texto")),
        rows = !!bandera
      )
    )
}

gt_voto <- anchos_v |>
  gt() |>
  cols_label(
    familia = "Familia",
    real_txt = "Real",
    tracker_texto = ancho["tracker"],
    mrp3584_texto = ancho["mrp3584"],
    multi_texto = ancho["multi"],
    cis_texto = ancho["cis"]
  ) |>
  cols_align(align = "center", columns = c(real_txt, ends_with("_texto"))) |>
  tab_style(
    style = cell_text(weight = "bold"),
    locations = cells_body(columns = real_txt)
  ) |>
  (\(g) Reduce(\(acc, m) pinta(acc, m), metodos, init = g))() |>
  cols_hide(all_of(paste0(metodos, "_fuera"))) |>
  tab_header(
    title = "29-N: voto previsto frente a resultado (%, sobre válidos)",
    subtitle = "Mediana [p5–p95] del pronóstico; resultado provisional, 99,9 % escrutado"
  ) |>
  tab_source_note(md(
    "Tracker: modelo conjunto de encuestas + error del consenso. MRP CIS 3584: MRP con el preelectoral del CIS + capa de error de encuesta. MRP multiencuesta: MRP de varias casas, sin capa de error. CIS publicado: estimación puntual del PDF. En rojo, el real fuera del IC90. Real: El País (30-nov). UPN-PP con el PP."
  )) |>
  tab_options(table.font.size = 13)

# ---- gt: escaños ----------------------------------------------------------------------
anchos_e <- te |>
  select(familia, metodo, texto, fuera) |>
  pivot_wider(
    names_from = metodo,
    values_from = c(texto, fuera),
    names_glue = "{metodo}_{.value}"
  ) |>
  left_join(real_esc, by = "familia") |>
  select(
    familia,
    real,
    all_of(paste0(metodos, "_texto")),
    all_of(paste0(metodos, "_fuera"))
  )

gt_esc <- anchos_e |>
  gt() |>
  cols_label(
    familia = "Familia",
    real = "Real",
    tracker_texto = ancho["tracker"],
    mrp3584_texto = ancho["mrp3584"],
    multi_texto = ancho["multi"],
    cis_texto = ancho["cis"]
  ) |>
  fmt_number(columns = real, decimals = 0, dec_mark = ",", sep_mark = ".") |>
  cols_align(align = "center", columns = c(real, ends_with("_texto"))) |>
  tab_style(
    style = cell_text(weight = "bold"),
    locations = cells_body(columns = real)
  ) |>
  (\(g) Reduce(\(acc, m) pinta(acc, m), metodos, init = g))() |>
  cols_hide(all_of(paste0(metodos, "_fuera"))) |>
  tab_header(
    title = "29-N: escaños previstos frente a resultado",
    subtitle = "Mediana [p5–p95] (CIS publicado: rango min–max); resultado provisional"
  ) |>
  tab_source_note(md(
    "En rojo, el real fuera del IC90 (para el CIS publicado, fuera de su rango). El MRP multiencuesta no lleva capa de error de encuesta (horquillas estrechas por diseño). ERC del CIS publicado es la candidatura ERC-Podemos. Real: eldiario.es / El País (30-nov)."
  )) |>
  tab_options(table.font.size = 13)

# ---- resumen de métricas ---------------------------------------------------------------
cinco <- c("PP", "PSOE", "VOX", "SUMAR", "PODEMOS")
doce <- setdiff(fam_fila, "SALF")
ema_v <- sapply(names(metodos_v), function(m) {
  t <- metodos_v[[m]] |> filter(familia %in% cinco)
  mean(
    abs(real_voto$real[match(t$familia, real_voto$familia)] - t$q50),
    na.rm = TRUE
  )
})
ema_e <- sapply(names(metodos_e), function(m) {
  t <- metodos_e[[m]] |> filter(familia %in% doce)
  mean(
    abs(real_esc$real[match(t$familia, real_esc$familia)] - t$q50),
    na.rm = TRUE
  )
})
cobertura <- sapply(names(metodos_e), function(m) {
  t <- metodos_e[[m]] |>
    filter(familia %in% doce) |>
    left_join(real_esc, by = "familia") |>
    mutate(dentro = real >= q05 & real <= q95)
  sprintf("%d de %d", sum(t$dentro, na.rm = TRUE), sum(!is.na(t$dentro)))
})
pct <- function(x) paste0(num_es(x), " %")
sim <- readRDS(file.path(vivo, "conjunto_sim.rds"))
may3584 <- read_csv(
  file.path(dir_mrp, "datos", "error_sin_ideol_mayorias.csv"),
  show_col_types = FALSE
) |>
  filter(capa == "3 + shocks provinciales")
resumen <- tribble(
  ~metrica                                                              , ~tracker                                                    , ~mrp3584                       , ~multi                 , ~cis                 ,
  "Corte de encuestas"                                                  , "23-nov"                                                    , "23-nov"                       , "29-oct"               , "12-nov"             ,
  "EMA voto (pp, 5 familias)"                                           , num_es(ema_v["tracker"])                                    , num_es(ema_v["mrp3584"])       , num_es(ema_v["multi"]) , num_es(ema_v["cis"]) ,
  "EMA escaños (12 familias)"                                           , num_es(ema_e["tracker"])                                    , num_es(ema_e["mrp3584"])       , num_es(ema_e["multi"]) , "—"                  ,
  "Escaños dentro del IC90"                                             , cobertura["tracker"]                                        , cobertura["mrp3584"]           , cobertura["multi"]     , cobertura["cis"]     ,
  "P(PP+VOX ≥ 176)"                                                     , "87,7 %"                                                    , pct(100 * may3584$p_ppvox_176) ,
  pct(100 * em$mayorias$prob[em$mayorias$mayoria == "PP + VOX >= 176"]) , "—"                                                         ,
  "P(PP > PSOE, escaños)"                                               , pct(100 * mean(sim$draws$PP > sim$draws$PSOE))              ,
  pct(100 * may3584$p_pp_mas_esc)                                       , pct(100 * em$resumen$p_mas_esc[em$resumen$partido == "PP"]) , "—"
)
gt_res <- resumen |>
  gt() |>
  cols_label(
    metrica = "",
    tracker = ancho["tracker"],
    mrp3584 = ancho["mrp3584"],
    multi = ancho["multi"],
    cis = ancho["cis"]
  ) |>
  cols_align(align = "center", columns = c(tracker, mrp3584, multi, cis)) |>
  tab_header(
    title = "29-N: resumen del postmortem por método",
    subtitle = "Resultado real: PP+VOX 186 (mayoría); PP primero en voto y escaños"
  ) |>
  tab_source_note(md(
    "EMA sobre las familias comunes entre métodos. El multiencuesta no lleva capa de error de encuesta y su corte es 6 días anterior. CIS publicado no da probabilidades ni mediana de escaños. Resultado real: PP+VOX ≥ 176 sí; PP > PSOE sí."
  )) |>
  tab_options(table.font.size = 13)

# ---- guardar y mostrar ------------------------------------------------------------------
gtsave(gt_voto, file.path(vivo, "postmortem_resumen_voto.html"))
gtsave(gt_esc, file.path(vivo, "postmortem_resumen_escanos.html"))
gtsave(gt_res, file.path(vivo, "postmortem_resumen_resumen.html"))
cat("guardados vivo/postmortem_resumen_{voto,escanos,resumen}.html\n")

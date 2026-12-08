# Compara lo publicado (tabla con semilla de CCAA) con la fase 2 de la semilla
# multinivel (VARIANTE=semilla_mn en 10, 11, 11b, 12, 21 y 41). Solo lee.
#
#   1. voto y escaños nacionales (método seg, participación del 80 % y 70,4 %)
#   2. primer partido por provincia: total y por tramo (18-34, 35-64, 65+)
#   3. Galicia, País Vasco y Navarra por las 7 edades: primero y su %
#
#   Rscript 2026/11/mrp-multiencuesta/completo/42_compara_semilla_mn.R

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(readr)
})
options(width = 160)
# VARIANTE: la que se compara con lo publicado (semilla_mn por defecto; semilla_mn_ct)
variante <- Sys.getenv("VARIANTE", "semilla_mn")
stopifnot(variante %in% c("semilla_mn", "semilla_mn_ct", "semilla_mn_np", "semilla_mn_gp"))
suf_v <- paste0("_", variante)
cat("comparando lo publicado con", variante, "\n")
dir_completo <- here::here("2026/11/mrp-multiencuesta/completo/datos")
lee <- function(f, suf) read_csv(file.path(dir_completo, paste0("escenarios_seg", suf), f),
                                 show_col_types = FALSE) |> filter(metodo == "seg")
partidos_ver <- c("PP", "PSOE", "VOX", "SUMAR", "PODEMOS", "ERC", "JUNTS", "BILDU", "PNV")

# ---- 1. Nacional -----------------------------------------------------------------

for (f in c("escenarios_voto.csv", "escenarios_escanos.csv")) {
  col <- if (f == "escenarios_voto.csv") "mediana" else "mediana"
  a <- lee(f, "") |> select(participacion, partido, publicado = all_of(col))
  b <- lee(f, suf_v) |> select(participacion, partido, semilla_mn = all_of(col))
  t <- inner_join(a, b, by = c("participacion", "partido")) |>
    filter(participacion %in% c("70,4 %", "80,0 %"), partido %in% partidos_ver) |>
    mutate(dif = semilla_mn - publicado)
  stopifnot(nrow(t) == 2 * length(partidos_ver), !anyNA(t))
  cat("\n==", f, "(mediana) ==\n")
  print(as.data.frame(t |> mutate(across(where(is.numeric), ~ round(.x, 1)))), row.names = FALSE)
}
may <- bind_rows(publicado = lee("escenarios_mayorias.csv", ""),
                 semilla_mn = lee("escenarios_mayorias.csv", suf_v), .id = "tabla") |>
  select(tabla, participacion, pp_vox_media, p_pp_vox_176)
cat("\n== PP + VOX ==\n")
print(as.data.frame(may), row.names = FALSE)

# ---- 2. Primer partido por provincia --------------------------------------------

a <- readRDS(file.path(dir_completo, "primero_segundo_80.rds"))
b <- readRDS(file.path(dir_completo, paste0("primero_segundo_80", suf_v, ".rds")))
prov <- readRDS(file.path(dir_completo, "tabla_post.rds")) |> distinct(cod, provincia)
compara <- function(x, y) {
  inner_join(filter(x, posicion == "Primer partido") |> select(cod, grupo, partido, pct, p1),
             filter(y, posicion == "Primer partido") |> select(cod, grupo, partido, pct, p1),
             by = c("cod", "grupo"), suffix = c("_pub", "_mn")) |>
    left_join(prov, by = "cod")
}
c_tot <- compara(a$total, b$total)
c_tra <- compara(a$tramos, b$tramos)
stopifnot(nrow(c_tot) == 52, nrow(c_tra) == 156)
cat("\n== primer partido: provincias que cambian ==\n")
print(bind_rows(c_tot, c_tra) |> filter(partido_pub != partido_mn) |>
        select(grupo, provincia, partido_pub, pct_pub, p1_pub, partido_mn, pct_mn, p1_mn) |>
        mutate(across(starts_with("pct"), ~ round(.x, 1)), across(starts_with("p1"), ~ round(.x, 2))) |>
        as.data.frame(), row.names = FALSE)
cat("\n== recuento del primero por tramo ==\n")
print(bind_rows(c_tot, c_tra) |>
        pivot_longer(c(partido_pub, partido_mn), names_to = "tabla", values_to = "partido") |>
        count(grupo, tabla, partido) |>
        pivot_wider(names_from = partido, values_from = n, values_fill = 0) |> as.data.frame(),
      row.names = FALSE)

# ---- 3. Galicia, País Vasco y Navarra por las 7 edades -------------------------

por_edad <- function(suf) {
  tp <- readRDS(file.path(dir_completo, paste0("tabla_post", suf, ".rds")))
  pc <- readRDS(file.path(dir_completo, paste0("posterior_celdas_80", suf, ".rds")))
  partidos <- setdiff(names(pc), c("draw", "celda", "part"))
  pc |>
    inner_join(select(tp, celda, N, provincia, ccaa, edad), by = "celda") |>
    filter(ccaa %in% c("Galicia", "País Vasco", "Navarra")) |>
    summarise(across(all_of(partidos), ~ sum(N * part * .x)), .by = c(draw, provincia, edad)) |>
    pivot_longer(all_of(partidos), names_to = "partido", values_to = "v") |>
    mutate(pct = 100 * v / sum(v), .by = c(draw, provincia, edad)) |>
    mutate(primero = pct == max(pct), .by = c(draw, provincia, edad)) |>
    summarise(pct = mean(pct), p1 = mean(primero), .by = c(provincia, edad, partido)) |>
    slice_max(pct, n = 1, by = c(provincia, edad))
}
ccaa_ok <- readRDS(file.path(dir_completo, "tabla_post.rds")) |> distinct(ccaa) |> pull()
stopifnot(all(c("Galicia", "País Vasco", "Navarra") %in% ccaa_ok))
e <- inner_join(por_edad(""), por_edad(suf_v), by = c("provincia", "edad"),
                suffix = c("_pub", "_mn"))
stopifnot(nrow(e) == 8 * 7)
cat("\n== Galicia, País Vasco, Navarra: primero por edad (80 %) ==\n")
print(e |> mutate(across(starts_with("pct"), ~ round(.x, 1)), across(starts_with("p1"), ~ round(.x, 2)),
                  cambia = ifelse(partido_pub != partido_mn, "<--", "")) |>
        arrange(provincia, edad) |> as.data.frame(), row.names = FALSE)

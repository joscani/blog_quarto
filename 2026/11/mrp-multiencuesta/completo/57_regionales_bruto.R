# ¿Por qué el MRP da a los partidos regionales menos que el seguimiento? (18 nov 2026, post V)
# Comparación en su territorio, voto a candidaturas (sin blancos), por provincia:
#   23-J:        resultado real (recuerdo de los targets, datos/targets_prov.rds)
#   bruto:       entrevistados con provincia conocida (voto + simpatía), sin ponderar
#   bruto_rec:   lo mismo reponderado para que el recuerdo del 23-J de la muestra de la
#                provincia sea el de la población (con ABST y NO_PODIA); sin participación
#   mrp:         modelo (MODELO, por defecto c24 en NumPyro), 70,4 %
#   seguimiento: reparto provincial del seguimiento (pronóstico para el 29-N)
#
#   Rscript 2026/11/mrp-multiencuesta/completo/57_regionales_bruto.R

pdf(NULL)
suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
})
options(width = 150)
d <- here::here("2026/11/mrp-multiencuesta/completo/datos")
dd <- here::here("2026/11/mrp-multiencuesta/datos")
suf <- Sys.getenv("MODELO", "_semilla_mn_lr_c24_numpyro")
cmp <- readRDS(file.path(d, paste0("compara_seguimiento", suf, ".rds")))$comparacion
ce <- readRDS(file.path(d, paste0("tabla_post", suf, ".rds")))
cod_prov <- distinct(ce, cod, provincia) |> mutate(prov = as.character(cod))
stopifnot(nrow(cod_prov) == 52)

territorio <- list(BILDU = c("Araba/Álava", "Bizkaia", "Gipuzkoa", "Navarra"),
                   PNV = c("Araba/Álava", "Bizkaia", "Gipuzkoa"),
                   ERC = c("Barcelona", "Girona", "Lleida", "Tarragona"),
                   JUNTS = c("Barcelona", "Girona", "Lleida", "Tarragona"),
                   BNG = c("A Coruña", "Lugo", "Ourense", "Pontevedra"),
                   CC = c("Las Palmas", "Santa Cruz de Tenerife"))
stopifnot(all(unlist(territorio) %in% cod_prov$provincia))
provs <- unique(unlist(territorio))

# 23-J y recuerdo de la población por provincia
rp <- readRDS(file.path(dd, "targets_prov.rds"))$rec_prov |>
  mutate(prov = as.character(prov), rec = as.character(rec)) |>
  left_join(cod_prov |> select(prov, provincia), by = "prov") |> filter(provincia %in% provs)
stopifnot(!anyNA(rp$provincia))
r23 <- rp |> filter(!rec %in% c("ABST", "NO_PODIA")) |>
  mutate(rec = if_else(rec == "CCA", "CC", rec), pct = 100 * N / sum(N), .by = provincia) |>
  select(provincia, partido = rec, j23 = pct)
pob_rec <- rp |> mutate(p_pob = N / sum(N), .by = provincia) |> select(provincia, rec, p_pob)

# encuestas con provincia
e <- readRDS(file.path(d, "encuestas_completo.rds")) |>
  filter(!is.na(prov), !is.na(voto_sim), voto_sim != "BLANCO") |>
  mutate(prov = as.character(prov), partido = as.character(voto_sim), partido = if_else(partido == "CCA", "CC", partido),
         rec = as.character(rec)) |>
  left_join(cod_prov |> select(prov, provincia), by = "prov") |> filter(provincia %in% provs)
stopifnot(!anyNA(e$provincia))
bruto <- e |> summarise(n = n(), .by = c(provincia, partido)) |> mutate(bruto = 100 * n / sum(n), n_prov = sum(n), .by = provincia)
# reponderado por recuerdo: peso = % de ese recuerdo en la población / % en la muestra (de la provincia)
er <- e |> filter(!is.na(rec)) |> add_count(provincia, rec, name = "n_rec") |> add_count(provincia, name = "n_p") |>
  left_join(pob_rec, by = c("provincia", "rec")) |>
  mutate(sin_pob = is.na(p_pob), w = coalesce(p_pob, 0) / (n_rec / n_p)) # recuerdo que no existe en la provincia: peso 0
stopifnot(!anyNA(er$w))
cat("entrevistados con un recuerdo que no existe en su provincia (peso 0):", sum(er$sin_pob), "de", nrow(er), "\n")
brec <- er |> summarise(w = sum(w), .by = c(provincia, partido)) |> mutate(bruto_rec = 100 * w / sum(w), .by = provincia) |> select(-w)

t <- bind_rows(lapply(names(territorio), \(p) tibble(partido = p, provincia = territorio[[p]]))) |>
  left_join(r23, by = c("provincia", "partido")) |>
  left_join(bruto |> select(provincia, partido, bruto, n_prov), by = c("provincia", "partido")) |>
  left_join(brec, by = c("provincia", "partido")) |>
  left_join(cmp |> select(provincia, partido, mrp = pct_mrp, seguimiento = pct_seguimiento), by = c("provincia", "partido")) |>
  left_join(distinct(bruto, provincia, n_prov2 = n_prov), by = "provincia") |>
  mutate(across(c(bruto, bruto_rec), \(v) coalesce(v, 0)), n_prov = n_prov2)
stopifnot(!anyNA(t$j23), !anyNA(t$mrp), !anyNA(t$seguimiento))
cat("\n== Partidos regionales en su territorio (% de voto a candidaturas) ==\n")
cat("n = entrevistados de la provincia que dan partido; bruto sin ponderar; bruto_rec reponderado por recuerdo\n")
t |> select(partido, provincia, n = n_prov, j23, bruto, bruto_rec, mrp, seguimiento) |>
  mutate(across(where(is.double), \(v) round(v, 1))) |> as.data.frame() |> print(row.names = FALSE)

saveRDS(t, file.path(d, paste0("regionales_bruto", suf, ".rds")))
cat("guardado: completo/datos/regionales_bruto", suf, ".rds\n", sep = "")
cat("\n== Media por partido (sin ponderar por provincia) ==\n")
t |> summarise(across(c(j23, bruto, bruto_rec, mrp, seguimiento), mean), .by = partido) |>
  mutate(across(where(is.double), \(v) round(v, 1))) |> as.data.frame() |> print(row.names = FALSE)

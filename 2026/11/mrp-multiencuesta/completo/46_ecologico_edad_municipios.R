# ¿Cambia el patrón de edad del voto entre comunidades? Pista con votos reales
# (16 nov 2026). Análisis ecológico por municipio, sin encuestas ni modelo MRP.
#
# Por municipio: % de PP, PSOE y VOX sobre voto válido del 23-J (mun_23j.rds)
# y % de mayores de 65 sobre la población de 18 y más (padrón 1-1-2022, INE
# tabla 33570). En Navarra, PP + UPN.
# Por comunidad, regresión ponderada por votos válidos:
#   logit(cuota) ~ pct_65 (en 10 puntos) + log10(población) + provincia
# La pendiente de pct_65 dice cuánto sube (logit) el partido por cada 10
# puntos más de mayores, a igual tamaño de municipio y dentro de la provincia.
#
# OJO, falacia ecológica: un municipio envejecido también es más rural, y el
# rural vota distinto a todas las edades. El tamaño lo corrige solo en parte.
# Sirve para comparar comunidades entre sí (¿Galicia es distinta?), no para
# estimar el voto de cada edad.
#
# Comparación final: desviación regional de la pendiente frente a la
# desviación del gradiente de edad del recuerdo en las encuestas (43).
#
# Entradas: descargas/33570.csv (o datos/padron_mun_edad_2022.rds si ya existe),
#           datos/mun_23j.rds, completo/datos/gradiente_edad_ccaa.rds
# Salidas:  datos/padron_mun_edad_2022.rds, completo/datos/ecologico_edad_municipios.rds
#
#   Rscript 2026/11/mrp-multiencuesta/completo/46_ecologico_edad_municipios.R

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
})
options(width = 160)
dir_proy <- here::here("2026/11/mrp-multiencuesta")
dir_datos <- file.path(dir_proy, "datos")
dir_completo <- file.path(dir_proy, "completo", "datos")

# ---- 1. Padrón 2022 por municipio y edad ------------------------------------------

f_padron <- file.path(dir_datos, "padron_mun_edad_2022.rds")
if (!file.exists(f_padron)) {
  lineas <- readLines(here::here("descargas/33570.csv"), encoding = "UTF-8")
  lineas <- lineas[startsWith(lineas, "Total;") & grepl(";1 de enero de 2022;", lineas, fixed = TRUE)]
  pad <- read.table(text = lineas, sep = ";", quote = "", stringsAsFactors = FALSE,
                    col.names = c("sexo", "municipio", "edad", "periodo", "total"))
  pad <- pad |>
    filter(grepl("^[0-9]{5} ", municipio)) |>
    transmute(cod = substr(municipio, 1, 5), nombre = sub("^[0-9]{5} ", "", municipio),
              edad, n = suppressWarnings(as.numeric(gsub(".", "", total, fixed = TRUE))))
  saveRDS(pad, f_padron)
}
pad <- readRDS(f_padron)
grupos <- c(sprintf("De %d a %d años", seq(0, 95, 5), seq(4, 99, 5)), "100 y más años")
stopifnot(all(grupos %in% pad$edad), "Todas las edades" %in% pad$edad)
pob <- pad |>
  mutate(n = coalesce(n, 0)) |>
  pivot_wider(id_cols = c(cod, nombre), names_from = edad, values_from = n, values_fill = 0)
# los grupos suman el total
stopifnot(max(abs(rowSums(pob[grupos]) - pob[["Todas las edades"]])) == 0)
inicio <- as.numeric(sub("^De (\\d+).*", "\\1", sub("100 y más años", "De 100", grupos)))
# 18 y más: 2/5 del grupo 15-19 (18 y 19) y todos desde 20
pob <- pob |>
  mutate(pob18 = 0.4 * `De 15 a 19 años` + rowSums(across(all_of(grupos[inicio >= 20]))),
         pob65 = rowSums(across(all_of(grupos[inicio >= 65]))),
         pct_65 = 100 * pob65 / pob18,
         pob_total = `Todas las edades`) |>
  select(cod, nombre, pob_total, pob18, pct_65)
cat("municipios en el padrón 2022:", nrow(pob), "\n")

# ---- 2. Voto del 23-J por municipio ------------------------------------------------

agrupa <- function(siglas) case_when(
  siglas %in% c("PP", "U.P.N.") ~ "PP", # en Navarra, PP + UPN
  grepl("^PSOE$|^PSC$|PSdeG|^PSE-EE|^PSIB|^PSN-PSOE|^PSOE-", siglas) ~ "PSOE",
  siglas == "VOX" ~ "VOX",
  .default = "resto")
mun <- readRDS(file.path(dir_datos, "mun_23j.rds")) |>
  mutate(cod = paste0(codigo_provincia, codigo_municipio))
validos <- mun |> distinct(cod, codigo_ccaa, codigo_provincia, votos_blancos, votos_candidaturas) |>
  mutate(validos = as.numeric(votos_candidaturas) + as.numeric(votos_blancos))
stopifnot(!anyDuplicated(validos$cod))
voto <- mun |>
  mutate(partido = agrupa(siglas)) |>
  filter(partido != "resto") |>
  summarise(votos = sum(as.numeric(votos)), .by = c(cod, partido)) |>
  pivot_wider(names_from = partido, values_from = votos, values_fill = 0) |>
  inner_join(validos, by = "cod")
# los votos de los tres no superan los válidos
stopifnot(all(voto$PP + voto$PSOE + voto$VOX <= voto$validos))
# comunidad desde la provincia (los códigos de CCAA de infoelectoral siguen otro orden)
prov_ccaa <- readRDS(file.path(dir_datos, "prov_ccaa.rds")) |>
  transmute(prov = sprintf("%02d", as.integer(as.character(prov))), ccaa = as.character(ccaa))
stopifnot(nrow(prov_ccaa) == 52)

d <- inner_join(voto, pob, by = "cod") |>
  mutate(prov = codigo_provincia) |>
  left_join(prov_ccaa, by = "prov")
cat("municipios del 23-J:", nrow(voto), " con padrón:", nrow(d),
    " sin padrón:", nrow(voto) - nrow(d), "\n")
stopifnot(!anyNA(d$ccaa), nrow(d) / nrow(voto) > 0.99)
# fuera: municipios con menos de 50 votos válidos (cuotas muy ruidosas) y Ceuta/Melilla (1 municipio)
d <- d |> filter(validos >= 50, !ccaa %in% c("Ceuta", "Melilla"))
cat("municipios en el análisis (>= 50 votos válidos):", nrow(d), "\n")

# ---- 3. Pendiente de pct_65 por comunidad y partido -----------------------------

pendiente <- function(dd, partido) {
  y <- dd[[partido]] / dd$validos
  y <- pmin(pmax(y, 0.5 / dd$validos), 1 - 0.5 / dd$validos) # sin 0 ni 1 exactos
  dd$z <- qlogis(y)
  dd$x <- dd$pct_65 / 10
  f <- if (n_distinct(dd$prov) > 1) z ~ x + log10(pob_total) + factor(prov) else z ~ x + log10(pob_total)
  m <- lm(f, data = dd, weights = validos)
  co <- summary(m)$coefficients
  tibble(partido = partido, b = co["x", 1], ee = co["x", 2], n_mun = nrow(dd))
}
partidos <- c("PP", "PSOE", "VOX")
res <- bind_rows(lapply(partidos, function(p) {
  bind_rows(
    pendiente(d, p) |> mutate(ccaa = "ESPAÑA"),
    bind_rows(lapply(split(d, d$ccaa), function(dd) pendiente(dd, p) |> mutate(ccaa = dd$ccaa[1])))
  )
}))
nac <- res |> filter(ccaa == "ESPAÑA") |> select(partido, b_nac = b)
res <- res |> left_join(nac, by = "partido") |> mutate(desv = b - b_nac, z_desv = desv / ee)
stopifnot(!anyNA(res$b))

cat("\n== pendiente: logit(cuota) por cada 10 puntos más de mayores de 65 (a igual tamaño y provincia) ==\n")
tabla <- res |>
  mutate(txt = sprintf("%+.2f (%.2f)", b, ee)) |>
  select(ccaa, n_mun, partido, txt) |>
  pivot_wider(names_from = partido, values_from = txt) |>
  arrange(ccaa != "ESPAÑA", ccaa)
print(as.data.frame(tabla), row.names = FALSE)

# ---- 4. ¿Coincide con las encuestas? ---------------------------------------------
# 43: d_enc = gradiente de edad del recuerdo (65+ frente a 21-34) de la CCAA
# menos el nacional. Aquí: desv = pendiente de la CCAA menos la nacional.
g43 <- readRDS(file.path(dir_completo, "gradiente_edad_ccaa.rds")) |>
  filter(rec %in% partidos) |>
  select(ccaa, partido = rec, d_enc, z_enc = z)
cmp <- inner_join(res |> filter(ccaa != "ESPAÑA"), g43, by = c("ccaa", "partido"))
cat("\n== desviación regional: ecológico frente a encuestas (43), PP / PSOE / VOX ==\n")
cat("pares:", nrow(cmp), "  correlación:", round(cor(cmp$desv, cmp$d_enc), 2),
    "  mismo signo:", sum(sign(cmp$desv) == sign(cmp$d_enc)), "de", nrow(cmp), "\n")
print(as.data.frame(cmp |> filter(ccaa == "Galicia") |> select(partido, desv, z_desv, d_enc, z_enc) |>
                      mutate(across(where(is.double), ~ round(.x, 2)))), row.names = FALSE)

saveRDS(list(res = res, cmp = cmp, datos = d), file.path(dir_completo, "ecologico_edad_municipios.rds"))

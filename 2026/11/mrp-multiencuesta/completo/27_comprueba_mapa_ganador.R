# Comprobación del mapa "Partido más votado por provincia" por tramo de edad
# (20_preguntas.R, sección 3.7), publicado en X.
#
# Se comprueba por caminos independientes de 20_preguntas.R:
#   A. Las 52 provincias de la tabla de postestratificación tienen el código
#      INE que corresponde a su nombre.
#   B. Cada polígono del mapa es la provincia de su código (nombres de
#      mapSpain, la fuente de la geometría).
#   C. La población de 18 y más por provincia es positiva y el total cuadra.
#   D. El ganador se recalcula con matrices y rowsum(), sin votos_por(), y
#      coincide con el de 20_preguntas.R.
#   E. El mapa no tiene provincias sin color.
# Además lista las provincias y tramos donde el ganador no es seguro.
#
#   Rscript 2026/11/mrp-multiencuesta/completo/27_comprueba_mapa_ganador.R   (~1 min)

library(tidyverse)
library(sf)

dir_completo <- here::here("2026/11/mrp-multiencuesta/completo/datos")

celdas <- readRDS(file.path(dir_completo, "tabla_post.rds")) |>
  mutate(tramo = case_when(edad %in% c("18-20", "21-24", "25-34") ~ "18-34",
                           edad == "65+" ~ "65+",
                           .default = "35-64"))
posterior <- readRDS(file.path(dir_completo, "posterior_celdas_80.rds"))
provincias_sf <- readRDS(file.path(dir_completo, "provincias_sf.rds"))
partidos <- setdiff(names(posterior), c("draw", "celda", "part"))

# Para comparar nombres: minúsculas, sin tildes ni signos
normaliza <- function(x) {
  x |> iconv(to = "ASCII//TRANSLIT") |> tolower() |> str_remove_all("[^a-z]")
}

# ---- A. Códigos INE de la tabla de postestratificación ----------------------------
# Lista oficial de códigos INE de provincia (una palabra clave de cada nombre)

ine <- tribble(
  ~cod, ~clave,
  1, "alava", 2, "albacete", 3, "alicante", 4, "almeria", 5, "avila", 6, "badajoz",
  7, "balears", 8, "barcelona", 9, "burgos", 10, "caceres", 11, "cadiz",
  12, "castellon", 13, "ciudadreal", 14, "cordoba", 15, "coruna", 16, "cuenca",
  17, "girona", 18, "granada", 19, "guadalajara", 20, "gipuzkoa", 21, "huelva",
  22, "huesca", 23, "jaen", 24, "leon", 25, "lleida", 26, "rioja", 27, "lugo",
  28, "madrid", 29, "malaga", 30, "murcia", 31, "navarra", 32, "ourense",
  33, "asturias", 34, "palencia", 35, "palmas", 36, "pontevedra", 37, "salamanca",
  38, "tenerife", 39, "cantabria", 40, "segovia", 41, "sevilla", 42, "soria",
  43, "tarragona", 44, "teruel", 45, "toledo", 46, "valencia", 47, "valladolid",
  48, "bizkaia", 49, "zamora", 50, "zaragoza", 51, "ceuta", 52, "melilla"
)

prov_celdas <- celdas |> distinct(cod, provincia)
a <- prov_celdas |>
  left_join(ine, by = "cod") |>
  mutate(ok = str_detect(normaliza(provincia), clave))
a |> filter(!ok) # debe salir vacía
stopifnot(nrow(prov_celdas) == 52, all(a$ok))

# ---- B. Geometría: cada código es la provincia que dice -----------------------------

nombres_mapspain <- mapSpain::esp_get_prov(moveCAN = TRUE, epsg = 4326, resolution = "10") |>
  st_drop_geometry() |>
  transmute(cod = as.integer(cpro), nombre_mapa = ine.prov.name)

b <- tibble(cod = provincias_sf$codigo_provincia) |>
  left_join(nombres_mapspain, by = "cod") |>
  left_join(ine, by = "cod") |>
  mutate(ok = str_detect(normaliza(nombre_mapa), clave))
b |> filter(!ok) # debe salir vacía
stopifnot(nrow(b) == 52, n_distinct(b$cod) == 52, all(b$ok))

# Y la geometría guardada es la misma que la de mapSpain (mismo código, mismo
# polígono): comparar el centroide de cada provincia
centro <- function(s, cod) {
  s |> mutate(cod = cod) |> st_point_on_surface() |> suppressWarnings() |>
    mutate(x = st_coordinates(geometry)[, 1], y = st_coordinates(geometry)[, 2]) |>
    st_drop_geometry() |> select(cod, x, y)
}
ref <- mapSpain::esp_get_prov(moveCAN = TRUE, epsg = 4326, resolution = "10")
dist_centros <- centro(provincias_sf, provincias_sf$codigo_provincia) |>
  inner_join(centro(ref, as.integer(ref$cpro)), by = "cod", suffix = c("", "_ref")) |>
  mutate(d = sqrt((x - x_ref)^2 + (y - y_ref)^2))
stopifnot(nrow(dist_centros) == 52, max(dist_centros$d) < 1e-6)

# Un vistazo geográfico: las del norte y del sur donde deben estar
dist_centros |>
  left_join(prov_celdas, by = "cod") |>
  filter(cod %in% c(15, 8, 41, 11, 28, 51, 52, 35, 38)) |>
  select(provincia, x, y)

# ---- C. Población ----------------------------------------------------------------

pob <- celdas |> summarise(N = sum(N), .by = c(cod, provincia)) |> arrange(desc(N))
stopifnot(all(pob$N > 0))
sum(pob$N) # unos 36,7 millones de 18 y más
head(pob, 5)

# ---- D. Ganador recalculado sin votos_por() -----------------------------------------
# Matriz de probabilidades (una fila por draw y celda) x votantes de la celda,
# sumada por draw, provincia y tramo con rowsum(); % por fila; media de los
# draws; el máximo de cada fila.

info <- celdas |> select(celda, cod, tramo, N)
pc <- posterior |> inner_join(info, by = "celda")
stopifnot(nrow(pc) == nrow(posterior))

votos <- as.matrix(pc[, partidos]) * (pc$N * pc$part)
clave_dpt <- paste(pc$draw, pc$cod, pc$tramo, sep = "|")
votos_dpt <- rowsum(votos, clave_dpt) # una fila por draw, provincia y tramo
pct_dpt <- 100 * votos_dpt / rowSums(votos_dpt)

partes <- str_split_fixed(rownames(pct_dpt), "\\|", 3)
clave_pt <- paste(partes[, 2], partes[, 3], sep = "|")
n_draws <- n_distinct(pc$draw)
pct_pt <- rowsum(pct_dpt, clave_pt) / n_draws # media de los draws

ganador_matriz <- tibble(
  clave = rownames(pct_pt),
  partido_m = colnames(pct_pt)[max.col(pct_pt, ties.method = "first")],
  pct_m = apply(pct_pt, 1, max)
) |>
  separate(clave, c("cod", "tramo"), sep = "\\|", convert = TRUE)

# El mismo cálculo que 20_preguntas.R (3.7): votos_por(c("cod", "tramo"))
ganador_20 <- pc |>
  summarise(across(all_of(partidos), ~ sum(N * part * .x)), .by = c(draw, cod, tramo)) |>
  pivot_longer(all_of(partidos), names_to = "partido", values_to = "votos") |>
  mutate(pct = 100 * votos / sum(votos), .by = c(draw, cod, tramo)) |>
  summarise(pct = mean(pct), .by = c(cod, tramo, partido)) |>
  slice_max(pct, n = 1, by = c(cod, tramo))

d <- ganador_20 |> full_join(ganador_matriz, by = c("cod", "tramo"))
stopifnot(nrow(d) == 52 * 3,
          all(d$partido == d$partido_m),
          all(abs(d$pct - d$pct_m) < 1e-8))

# ---- E. El mapa no tiene huecos -------------------------------------------------------

mapa <- provincias_sf |> left_join(ganador_20, by = c("codigo_provincia" = "cod"))
stopifnot(nrow(mapa) == 52 * 3, !anyNA(mapa$partido))

cat("\nComprobaciones A-E superadas\n")

# ---- Lo que hay que saber al leer el mapa -----------------------------------------------

# Cuántas provincias gana cada partido en cada tramo
ganador_20 |> count(tramo, partido) |> pivot_wider(names_from = tramo, values_from = n, values_fill = 0)

# Contar: en qué % de draws gana el partido del mapa, y ventaja sobre el segundo
seguridad <- pc |>
  summarise(across(all_of(partidos), ~ sum(N * part * .x)), .by = c(draw, cod, tramo)) |>
  pivot_longer(all_of(partidos), names_to = "partido", values_to = "votos") |>
  mutate(pct = 100 * votos / sum(votos), primero = pct == max(pct), .by = c(draw, cod, tramo)) |>
  summarise(p_gana = mean(primero), pct = mean(pct), .by = c(cod, tramo, partido))

dudosas <- seguridad |>
  semi_join(ganador_20, by = c("cod", "tramo", "partido")) |>
  left_join(
    seguridad |> anti_join(ganador_20, by = c("cod", "tramo", "partido")) |>
      slice_max(pct, n = 1, by = c(cod, tramo), with_ties = FALSE) |>
      select(cod, tramo, segundo = partido, pct_segundo = pct),
    by = c("cod", "tramo")
  ) |>
  left_join(prov_celdas, by = "cod") |>
  mutate(ventaja = pct - pct_segundo) |>
  filter(p_gana < 0.8) |>
  arrange(p_gana)

dudosas |>
  mutate(across(c(pct, pct_segundo, ventaja), \(x) round(x, 1)), p_gana = round(p_gana, 2)) |>
  select(tramo, provincia, partido, pct, segundo, pct_segundo, ventaja, p_gana) |>
  print(n = Inf)

nrow(dudosas) # provincias y tramos donde el ganador del mapa gana en menos del 80 % de los draws

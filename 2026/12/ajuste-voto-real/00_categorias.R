# Categorías comunes para ajustar los dos MRP al resultado real del 29-N.
#
# Convenciones del repo (22_postmortem_compara.R, 12_escenarios_voto_seg.R,
# mrp-preelectoral-cis/00_partidos.R):
#   - UPN-PP (Navarra) va al PP.
#   - FRENTES = FA + Compromís + UPC + Ara Més (los "Frentes" de El País).
#     Cada frente se presenta en un territorio distinto, así que ajustar
#     FRENTES por provincia equivale a ajustar cada lista.
#   - Podemos va aparte donde se presenta (40 provincias). En la C. Valenciana,
#     Baleares y Canarias va dentro del frente; en Cataluña, dentro de ERC.
#
# Categorías del ajuste:
cats_ajuste <- c(
  "PP", "PSOE", "VOX", "FRENTES", "PODEMOS", "ERC", "JUNTS", "BILDU", "PNV",
  "BNG", "CCA", "AA", "SALF", "OTROS", "BLANCO"
)
# El multiencuesta no tiene SALF (va en OTROS). Al ajustarlo, SALF real va a OTROS.
cats_multi <- setdiff(cats_ajuste, "SALF")

# ---- resultado real: cabecera nacional (votomunicipal.es) -> categoría -------------
cabecera_a_cat <- c(
  "PP" = "PP", "UPN-PP" = "PP",
  "PSOE" = "PSOE",
  "Vox" = "VOX",
  "Frente Amplio" = "FRENTES", # incluye Comuns-Front Ampli y Ara Més-EU-MS (Baleares)
  "Compromís" = "FRENTES",     # Compromís-EUPV-Podem-ERPV
  "NC" = "FRENTES",            # NC-BC, Podemos, IU, Sumar = UPC (Canarias)
  "Podemos" = "PODEMOS",
  "ERC" = "ERC",
  "Junts" = "JUNTS",
  "EH Bildu" = "BILDU",
  "PNV" = "PNV",
  "BNG" = "BNG",
  "CC" = "CCA", "1ºCAN-CCa" = "CCA",
  "Adelante Andalucía" = "AA",
  "SALF" = "SALF"
)
cat_real <- function(cabecera) {
  out <- unname(cabecera_a_cat[cabecera])
  out[is.na(out)] <- "OTROS"
  out
}

# ---- MRP del CIS 3584 (partidos_29n) -> categorías del ajuste ----------------------
cis_a_cat <- c(
  PSOE = "PSOE", PP = "PP", VOX = "VOX",
  FA = "FRENTES", COMPROMIS = "FRENTES", UPC = "FRENTES", ARA_MES = "FRENTES",
  PODEMOS = "PODEMOS", ERC = "ERC", JUNTS = "JUNTS", BILDU = "BILDU", PNV = "PNV",
  BNG = "BNG", AA = "AA", CCA = "CCA", SALF = "SALF", OTROS = "OTROS", BLANCO = "BLANCO"
)

# ---- multiencuesta (categorías del 23-J) -> mapa del 29-N ---------------------------
# Entrada: data frame con columnas de probabilidad PP, PSOE, ..., UPN, OTROS, BLANCO
# y una columna ccaa y otra provincia. Sale con las columnas cats_multi.
# Reglas (deterministas, una sola pasada, sin bucles):
#   - Navarra: PP += UPN (lista UPN-PP), como navarra_junta en 12_escenarios_voto_seg.R.
#   - C. Valenciana, Baleares, Canarias: FRENTES = SUMAR + PODEMOS (regla "unida").
#   - Cataluña: ERC += PODEMOS. Podemos no se presenta y va en la lista de ERC
#     (nota E del avance del 3584). 09_mapa_29N.R lo repartía con Dirichlet
#     ERC/SUMAR/fuera; aquí va entero a ERC porque es la lista que lo incluye.
#   - Teruel: CHA-FA no se presenta. SUMAR va 0,9 a PSOE y 0,1 fuera: la media
#     de Dirichlet(PSOE 9, fuera 1) de 09_mapa_29N.R.
#   - Ceuta y Melilla: ni FA ni Podemos. Su voto sale y se renormaliza
#     (sin regla previa en el repo: decisión de este post).
a_29n_multi <- function(d) {
  ccaa <- as.character(d$ccaa)
  prov <- as.character(d$provincia)
  unida <- ccaa %in% c("Comunitat Valenciana", "Baleares", "Canarias")
  cat_ <- ccaa == "Cataluña"
  teruel <- prov == "Teruel"
  ceme <- ccaa %in% c("Ceuta", "Melilla")

  d$PP <- d$PP + d$UPN
  d$FRENTES <- d$SUMAR + ifelse(unida, d$PODEMOS, 0)
  d$ERC <- d$ERC + ifelse(cat_, d$PODEMOS, 0)
  d$PODEMOS <- ifelse(unida | cat_ | ceme, 0, d$PODEMOS)
  d$PSOE <- d$PSOE + ifelse(teruel, 0.9 * d$FRENTES, 0)
  d$FRENTES <- ifelse(teruel | ceme, 0, d$FRENTES)

  m <- as.matrix(d[, cats_multi])
  m <- m / rowSums(m)
  d[, cats_multi] <- m
  d[, setdiff(names(d), c("SUMAR", "UPN"))]
}

# ---- partidos sin votos reales en la provincia -> probabilidad 0 ------------------
# Con probabilidad > 0 en el modelo y 0 votos reales, el ajuste no converge
# (su delta iría a -Inf). Se ponen a 0 y se renormaliza: sus votantes se reparten
# en proporción al resto de su celda. Casos en el MRP del CIS 3584 (comprobado el
# 6 dic 2026 contra votos_29n_prov.rds): SALF no se presentó en Ciudad Real,
# Girona, Gipuzkoa, Lleida, Cantabria ni Bizkaia; Podemos, en Ceuta.
# P: matriz celdas x categorías; cod: provincia de cada fila; votos: votos_29n_prov.rds
mascara_real <- function(P, cod, votos) {
  cats <- colnames(P)
  V <- votos |>
    dplyr::filter(categoria %in% cats) |>
    tidyr::pivot_wider(id_cols = cod, names_from = categoria, values_from = votos)
  M <- as.matrix(V[match(cod, V$cod), cats]) > 0
  P <- P * M
  P / rowSums(P)
}

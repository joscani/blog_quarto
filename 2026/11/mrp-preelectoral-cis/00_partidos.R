# Candidaturas del 29-N en el preelectoral del CIS (3584) y su territorio.
#
# La P3R (intención) y la P5a (voto + simpatía) solo ofrecen en cada sitio
# las candidaturas que se presentan allí (nota E del avance, comprobado por
# provincia en datos/avance_3584.rds):
#   - C. Valenciana: "Compromís: Front Valencià" recoge Compromís, FA, Podemos y ERPV;
#   - Canarias: "UPC" recoge NC-BC, FA y Podemos;
#   - Baleares: "Ara Més-Front Ampli" recoge Més, FA, Podemos y ERC;
#   - Cataluña: "ERC" incluye a Podemos (campaña conjunta);
#   - Navarra: "UPN-PP" junta UPN y PP; "Geroa Bai" incluye al PNV;
#   - Teruel: FA no se presenta (confirmado por José, 12 nov 2026).
#   - Ceuta y Melilla: sin FA; Melilla, sin Podemos. Deducido de los ceros
#     del avance (menos de 100 entrevistas): sin comprobar con las listas.
#
# Por eso aquí, a diferencia de mrp-multiencuesta, el voto ya viene con el mapa
# del 29-N y no hacen falta las reglas Dirichlet de 09_mapa_29N.R.
#
# Decisiones:
#   - UPN-PP (Navarra) va a PP: es la lista del PP allí.
#   - Geroa Bai, Teruel Existe, Soria Ya, PACMA, Democracia 21, etc. van a OTROS.
#   - SALF tiene categoría propia (1,4 % en la estimación del CIS); se supone
#     que se presenta en todas: sus ceros por provincia no siguen un patrón.
#   - El recuerdo del 23-J usa rec_lv de mrp-multiencuesta (sin cambios), porque
#     los targets del raking son los mismos.

source("2026/11/mrp-multiencuesta/00_partidos.R") # rec_lv, recod_cis_partido (recuerdo)
prov_tab <- readr::read_csv("2026/11/mrp-preelectoral-cis/datos/provincias.csv", show_col_types = FALSE)

partidos_29n <- c(
  "PSOE", "PP", "VOX", "FA", "PODEMOS", "ERC", "JUNTS", "BILDU", "PNV", "BNG",
  "COMPROMIS", "AA", "UPC", "ARA_MES", "CCA", "SALF", "OTROS", "BLANCO"
)

# Etiquetas de la P3R / P5a del avance -> partidos_29n
etiquetas_3584 <- c(
  "PSOE" = "PSOE",
  "PP" = "PP",
  "UPN-PP" = "PP",
  "VOX" = "VOX",
  "Frente Amplio (CHA-FA en Aragón y Comuns-FA en Cataluña)" = "FA",
  "Sumar" = "FA", # 3 dic 2026: el 3582 (antes de las candidaturas) ofrece "Sumar"; el 3584 no la usa
  "Podemos" = "PODEMOS",
  "ERC" = "ERC",
  "Junts" = "JUNTS",
  "EH Bildu" = "BILDU",
  "EAJ-PNV" = "PNV",
  "BNG" = "BNG",
  "Compromís: Front Valencià" = "COMPROMIS",
  "Adelante Andalucía" = "AA",
  "UPC (Unidad del Pueblo Canario)" = "UPC",
  "Ara Més-Front Ampli" = "ARA_MES",
  "Coalición Canaria-Municipalistas Primero Canarias" = "CCA",
  "CCa" = "CCA", # 3 dic 2026: así en el 3582
  "UPN" = "PP", # 3 dic 2026: el 3582 la ofrece sola; el 29-N va en UPN-PP
  "Se Acabó la Fiesta" = "SALF",
  "Se Acabó La Fiesta" = "SALF", # así en los microdatos (INTENCIONGR, VOTOSIMG)
  "En blanco" = "BLANCO"
)
# Respuestas que no son voto a una candidatura (P3R y P5a)
no_validos_3584 <- c(
  "Voto nulo", "No votaría", "No sabe todavía", "N.C.", "N.S.", "Ninguno"
)

# Etiqueta -> partidos_29n. Lo no listado y válido va a OTROS; lo no válido, NA.
recod_3584 <- function(x) {
  x <- as.character(x)
  out <- unname(etiquetas_3584[x])
  out[is.na(out) & !is.na(x)] <- "OTROS"
  out[x %in% no_validos_3584] <- NA_character_
  out
}

# Territorio: CCAA donde se presenta cada candidatura, y provincias excluidas
territorio_29n <- list(
  FA = list(fuera_ccaa = c("Comunitat Valenciana", "Baleares", "Canarias", "Ceuta", "Melilla"), fuera_prov = 44L), # Teruel
  PODEMOS = list(fuera_ccaa = c("Comunitat Valenciana", "Baleares", "Canarias", "Cataluña", "Melilla")),
  ERC = list(solo_ccaa = "Cataluña"),
  JUNTS = list(solo_ccaa = "Cataluña"),
  BILDU = list(solo_ccaa = c("País Vasco", "Navarra")),
  PNV = list(solo_ccaa = "País Vasco"),
  BNG = list(solo_ccaa = "Galicia"),
  COMPROMIS = list(solo_ccaa = "Comunitat Valenciana"),
  AA = list(solo_ccaa = "Andalucía"),
  UPC = list(solo_ccaa = "Canarias"),
  ARA_MES = list(solo_ccaa = "Baleares"),
  CCA = list(solo_ccaa = "Canarias")
)

# 3 dic 2026: en encuestas anteriores a las candidaturas (3582), "Sumar" (FA) y
# "Podemos" donde no se presentan van a la coalición de la nota E del avance.
# FA en Ceuta, Melilla y Teruel sigue fuera (va a OTROS).
a_frente_29n <- function(p, ccaa) {
  ccaa <- as.character(ccaa)
  frente <- c("Comunitat Valenciana" = "COMPROMIS", "Baleares" = "ARA_MES", "Canarias" = "UPC")[ccaa]
  dplyr::case_when(
    p %in% c("FA", "PODEMOS") & !is.na(frente) ~ unname(frente),
    p == "PODEMOS" & ccaa == "Cataluña" ~ "ERC",
    TRUE ~ p
  )
}

# Matriz provincia (1..52) x partidos_29n: 1 si se presenta, 0 si no
mascara_29n <- function() {
  m <- matrix(1, nrow = 52, ncol = length(partidos_29n), dimnames = list(prov_tab$prov, partidos_29n))
  for (p in names(territorio_29n)) {
    r <- territorio_29n[[p]]
    fuera <- rep(FALSE, 52)
    if (!is.null(r$solo_ccaa)) fuera <- fuera | !prov_tab$ccaa %in% r$solo_ccaa
    if (!is.null(r$fuera_ccaa)) fuera <- fuera | prov_tab$ccaa %in% r$fuera_ccaa
    if (!is.null(r$fuera_prov)) fuera <- fuera | prov_tab$prov %in% r$fuera_prov
    m[fuera, p] <- 0
  }
  m
}

# Definición común de partidos y territorios. La usan 02, 03, 04 y 05.

# SUMAR agrupa los partidos de la coalición del 23-J salvo Podemos, que desde
# el mapa del 29-N compite por su lado (en el recuerdo del 23-J, en cambio, iba
# dentro de la coalición y no existe como categoría propia). Los nacionalistas
# y regionalistas van cada uno por su lado.
partidos_lv <- c(
  "PP",
  "PSOE",
  "VOX",
  "SUMAR",
  "PODEMOS",
  "ERC",
  "JUNTS",
  "AC",
  "BILDU",
  "PNV",
  "BNG",
  "CCA",
  "AA",
  "UPN",
  "OTROS"
)

# Aliança Catalana (AC) no se presentó a las generales del 23-J, así que no
# existe en el recuerdo de voto; Podemos tampoco como categoría propia. AA
# (Adelante Andalucía) tampoco se presentó en las generales y va como
# categoría propia solo en la intención (el recuerdo de AA va a OTROS).
rec_lv <- c(setdiff(partidos_lv, c("AC", "PODEMOS", "AA")), "ABST", "NO_PODIA")

# Comunidades en las que se presenta cada partido regional (23-J). Fuera de
# ellas su probabilidad es un cero estructural.
territorio <- list(
  ERC = "Cataluña",
  JUNTS = "Cataluña",
  AC = "Cataluña",
  BILDU = c("País Vasco", "Navarra"),
  PNV = "País Vasco",
  BNG = "Galicia",
  CCA = "Canarias",
  AA = "Andalucía",
  UPN = "Navarra"
)

# Encuestas que ofrecen AA (Adelante Andalucía) como opción de respuesta,
# comprobado en los cuestionarios (etiquetas de valores de los .sav y opciones
# del CSV de Ateneo). En las demás, los ceros de AA son de diseño del
# cuestionario, no evidencia: su verosimilitud se condiciona a no-AA
# (función multinomial_cond en funciones.stan). La máscara va por estudio,
# que es la clave de agregación de las celdas de voto (03_celdas.R).
encuestas_con_aa <- c(
  "CIS 3567",
  "CIS 3571",
  "CIS 3577",
  "CIS 3582",
  "40dB flash oct",
  "40dB nov" # pendiente (prueba con_nov): 28 votos a AA en p3
)

# TRUE si el partido p se puede votar en la comunidad ccaa
se_presenta <- function(p, ccaa) {
  p <- as.character(p)
  ccaa <- as.character(ccaa)
  out <- rep(TRUE, length(p))
  for (r in names(territorio)) {
    i <- !is.na(p) & p == r
    out[i] <- ccaa[i] %in% territorio[[r]]
  }
  out
}

# Matriz celdas x partidos con 1 donde el partido se presenta y 0 donde no
mascara_territorio <- function(ccaa, partidos = partidos_lv) {
  sapply(partidos, function(p) {
    as.numeric(se_presenta(rep(p, length(ccaa)), ccaa))
  })
}

# Etiquetas del CIS -> partidos_lv. Lo que no se reconoce va a OTROS.
# El 3582 añade "Frente Amplio" y "Comuns Sumar". "Coalición de izquierdas"
# ya estaba en el 3577; en el post de octubre iba a OTROS (21 casos).
# "En Comú Podem" y "Comuns Sumar" son los Comuns (FA en Cataluña): van con
# SUMAR. "Podemos" y "Unidas Podemos" son ya categoría propia y van aparte
# (caso anterior en recod_cis_partido).
sumar_cis <- c(
  "Sumar",
  "IU",
  "Compromís",
  "Más Madrid",
  "CHA",
  "Frente Amplio",
  "Comuns Sumar",
  "Coalición de izquierdas",
  "En Comú Podem",
  "Por Andalucía"
) # aparecen en el CIS 3567
regionales_cis <- c(
  ERC = "ERC",
  JUNTS = "Junts",
  AC = "Aliança Catalana",
  BILDU = "EH Bildu",
  PNV = "EAJ-PNV",
  BNG = "BNG",
  CCA = "CCa",
  UPN = "UPN"
)

recod_cis_partido <- function(x, no_validos, aa = TRUE) {
  x <- as.character(x)
  out <- dplyr::case_when(
    x == "PP" ~ "PP",
    x == "PSOE" ~ "PSOE",
    x == "VOX" ~ "VOX",
    x == "Adelante Andalucía" & aa ~ "AA",
    x %in% c("Podemos", "Unidas Podemos") ~ "PODEMOS",
    x %in% sumar_cis ~ "SUMAR",
    x %in% no_validos ~ NA_character_,
    TRUE ~ "OTROS"
  )
  reg <- match(x, regionales_cis)
  out[!is.na(reg)] <- names(regionales_cis)[reg[!is.na(reg)]]
  out
}

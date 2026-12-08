# Datos de la variante por bloques (recuerdo latente) para numpyro/mrp_3584_np.py --rl.
#
# Idea de Kiko Llaneras escrita como modelo de medida, igual que
# mrp-multiencuesta/track10/stan/mrp_cis_rl.stan:
#   - un votante de SUMAR del 23-J que hoy vota PSOE dice "PSOE" con prob. m_izq;
#   - uno del PP que hoy vota VOX dice "VOX" con prob. m_der;
#   - supuesto que identifica m: la mezcla verdadera dentro del bloque en cada celda
#     es la de la tabla.
# Cambio frente a track10 (23 nov 2026): las celdas llevan tramo de ideología, así
# que la mezcla se toma de la tabla ampliada (prov x sexo x edad x edu x tramo,
# tabla_ideol_3584.rds). Con la tabla base se supondría que SUMAR y PSOE tienen la
# misma ideología, y m absorbería esa diferencia.
# Limitación: P(tramo | celda) se estimó con el recuerdo declarado.
#
# Grupos g del recuento de recuerdo declarado: todas las variables de la fila salvo
# el recuerdo (prov, sexo, edad, edu, tramo, seguro/dudoso).
#
# Entrada: datos/celdas_3584_ideol.rds, datos/tabla_ideol_3584.rds
# Salida:  datos/rl_<fuente>[_ideol].npz (índices 0-based para Python)
#
#   Rscript 2026/11/mrp-preelectoral-cis/11_datos_rl.R

suppressMessages(library(dplyr))
dir_datos <- "2026/11/mrp-preelectoral-cis/datos"
# FUENTE=rlfalsos: celdas de los datos falsos (14_falsos_rl.R); la tabla es la misma
fuente <- Sys.getenv("FUENTE", "3584")
# IDEOL=0 (2 dic 2026): celdas sin ideología; la mezcla sale de la tabla base en largo
# (participacion_3584.rds: prov x sexo x edad x edu x rec, mismo total que la ampliada).
con_ideol <- Sys.getenv("IDEOL", "1") == "1"
suf <- paste0(fuente, if (con_ideol) "_ideol" else "")
x <- readRDS(file.path(dir_datos, paste0("celdas_", suf, ".rds")))
celdas <- x$celdas
lv <- x$lv
y <- x$datos$y
stopifnot(nrow(y) == nrow(celdas))

if (con_ideol) {
  tab <- readRDS(file.path(dir_datos, "tabla_ideol_3584.rds")) |>
    mutate(clave = paste(prov, sexo, edad, edu, ideol3))
  clave_fila <- with(celdas, paste(prov, as.character(sexo), as.character(edad), as.character(edu), as.character(ideol3)))
} else {
  # 3 dic 2026: la tabla de la propia fuente (antes, siempre la del 3584)
  tab <- readRDS(file.path(dir_datos, paste0("participacion_", fuente, ".rds"))) |>
    mutate(clave = paste(prov, sexo, edad, edu))
  clave_fila <- with(celdas, paste(prov, as.character(sexo), as.character(edad), as.character(edu)))
}
stopifnot(!anyDuplicated(paste(tab$clave, tab$rec)))
n_tabla <- function(r) {
  t_r <- tab |> filter(rec == r)
  v <- t_r$N[match(clave_fila, t_r$clave)]
  ifelse(is.na(v), 0, v)
}
N_psoe <- n_tabla("PSOE")
N_sumar <- n_tabla("SUMAR")
N_pp <- n_tabla("PP")
N_vox <- n_tabla("VOX")

rec <- as.character(celdas$rec)
en_izq <- rec %in% c("PSOE", "SUMAR") & N_psoe > 0 & N_sumar > 0
en_der <- rec %in% c("PP", "VOX") & N_pp > 0 & N_vox > 0
cat("filas izq:", sum(rec %in% c("PSOE", "SUMAR")), " con latente:", sum(en_izq), "\n")
cat("filas der:", sum(rec %in% c("PP", "VOX")), " con latente:", sum(en_der),
    " (sin latente: VOX no se presentó el 23-J o N = 0 en la tabla)\n")
rho_i <- ifelse(en_izq, N_sumar / N_psoe, 1)
rho_d <- ifelse(en_der, N_pp / N_vox, 1)

n <- rowSums(y)
celdas$fila <- seq_len(nrow(celdas))
celdas$n <- n
celdas$g <- paste(clave_fila, celdas$seg)
gi <- celdas[en_izq, ] |>
  summarise(fila = first(fila), dice = sum(n[rec == "PSOE"]), bloque = sum(n), .by = g)
gd <- celdas[en_der, ] |>
  summarise(fila = first(fila), dice = sum(n[rec == "VOX"]), bloque = sum(n), .by = g)

# Comprobaciones: recuentos y que cada grupo comparte celda de tabla
stopifnot(
  sum(gi$bloque) == sum(n[en_izq]), sum(gd$bloque) == sum(n[en_der]),
  sum(gi$dice) == sum(n[en_izq & rec == "PSOE"]), sum(gd$dice) == sum(n[en_der & rec == "VOX"]),
  all(is.finite(rho_i)), all(is.finite(rho_d))
)
pct <- function(a, b) round(100 * a / b, 1)
cat("declaran PSOE en el bloque izq:", sum(gi$dice), "/", sum(gi$bloque), "=", pct(sum(gi$dice), sum(gi$bloque)),
    "%  tabla (mismos grupos):", pct(sum(gi$bloque / (1 + rho_i[gi$fila])), sum(gi$bloque)), "%\n")
cat("declaran VOX en el bloque der:", sum(gd$dice), "/", sum(gd$bloque), "=", pct(sum(gd$dice), sum(gd$bloque)),
    "%  tabla (mismos grupos):", pct(sum(gd$bloque / (1 + rho_d[gd$fila])), sum(gd$bloque)), "%\n")

suppressMessages(library(reticulate))
use_virtualenv("~/.virtualenvs/r-mrp-numpyro", required = TRUE)
np <- import("numpy")
f <- file.path(dir_datos, paste0("rl_", suf, ".npz"))
np$savez_compressed(
  f,
  r_psoe = np$array(match("PSOE", lv$rec) - 1L), r_sumar = np$array(match("SUMAR", lv$rec) - 1L),
  r_pp = np$array(match("PP", lv$rec) - 1L), r_vox = np$array(match("VOX", lv$rec) - 1L),
  j_psoe = np$array(match("PSOE", lv$voto) - 1L), j_vox = np$array(match("VOX", lv$voto) - 1L),
  rho_i = np$array(rho_i), rho_d = np$array(rho_d),
  lat_i = np$array(as.integer(en_izq)), lat_d = np$array(as.integer(en_der)),
  gi_fila = np$array(gi$fila - 1L), gi_dice = np$array(gi$dice), gi_bloque = np$array(gi$bloque),
  gd_fila = np$array(gd$fila - 1L), gd_dice = np$array(gd$dice), gd_bloque = np$array(gd$bloque)
)
cat("guardado", f, "\n")

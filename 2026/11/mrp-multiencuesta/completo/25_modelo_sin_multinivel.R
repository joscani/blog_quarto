# Regresión SIN multinivel + postestratificación ("RP", sin la M)
#
# Para comparar con el MRP: mismo voto (voto_sim), mismas entrevistas y las
# mismas variables de la tabla de postestratificación, pero con efectos fijos.
# Cada provincia, edad, nivel de estudios o recuerdo tiene su coeficiente, que
# se estima solo con sus datos: no hay partial pooling hacia la media.
#
#   voto_sim ~ sexo + edad + edu + rec + provincia + casa   (logit multinomial)
#
# Postestratificación como el MRP:
#   - casa media: la media de las predicciones con las casas que tienen
#     entrevistas en la comunidad de la celda. Una casa sin entrevistas en una
#     comunidad no informa de sus partidos regionales: su coeficiente para ERC,
#     AA, BNG... no está identificado y puede tomar cualquier valor (con More in
#     Common, el modelo daba un 43 % a ERC en Barcelona). En el MRP ese efecto
#     se encoge hacia 0 por el partial pooling;
#   - participación: la de cada celda en el MRP (media de su posterior), para
#     que lo único que cambie sea el modelo de voto.
#
# Ojo: 18-20 y recuerdo "no podía votar" son el mismo grupo. Sus dos
# coeficientes no se pueden separar, pero la predicción de la celda sí está
# identificada.
#
# Salida: completo/datos/pred_sin_m.rds (una fila por celda y partido)
#
#   Rscript 2026/11/mrp-multiencuesta/completo/25_modelo_sin_multinivel.R   (~1-2 min)

library(tidyverse)
library(nnet)

dir_completo <- here::here("2026/11/mrp-multiencuesta/completo/datos")

celdas <- readRDS(file.path(dir_completo, "tabla_post.rds"))
encuestas <- readRDS(file.path(dir_completo, "encuestas_completo.rds"))
posterior <- readRDS(file.path(dir_completo, "posterior_celdas_80.rds"))
partidos <- setdiff(names(posterior), c("draw", "celda", "part"))

# ---- Datos -------------------------------------------------------------------
# Entrevistas con partido y con todas las variables del modelo

datos <- encuestas |>
  filter(!is.na(voto_sim), !is.na(prov), !is.na(edu), !is.na(rec)) |>
  mutate(sexo = factor(if_else(sexo == "H", "Hombres", "Mujeres"), levels(celdas$sexo)),
         # como el MRP (10_datos_voto_seg.R): Aliança Catalana va en OTROS
         voto = factor(if_else(voto_sim == "AC", "OTROS", as.character(voto_sim)), partidos),
         prov = factor(prov),
         casa = factor(casa))

nrow(datos)
count(datos, voto, sort = TRUE) |> print(n = Inf)
stopifnot(!anyNA(datos$voto))

# ---- Ajuste ------------------------------------------------------------------
# 15 categorías y unos 80 coeficientes por categoría: hay que subir MaxNWts.
# Sin penalización (decay = 0): es la regresión clásica, sin shrinkage.

fit <- multinom(voto ~ sexo + edad + edu + rec + prov + casa, data = datos,
                MaxNWts = 5000, maxit = 2000, decay = 0, trace = FALSE)
fit$convergence # 0 = convergió
saveRDS(fit, file.path(dir_completo, "fit_sin_m.rds"))

# ---- Predicción para cada celda, casa media ------------------------------------

celdas_pred <- celdas |>
  mutate(prov = factor(cod, levels(datos$prov)))

# 52 provincias en las celdas; si alguna no tuviese entrevistas no se podría
# predecir (sin multinivel no hay de dónde tomarla)
stopifnot(!anyNA(celdas_pred$prov))

casas <- levels(datos$casa)

# Qué casas tienen entrevistas en cada comunidad (en los datos del modelo)
casas_ccaa <- datos |> distinct(ccaa, casa) |> mutate(tiene = 1)
casas_ccaa |> count(ccaa, name = "casas") |> print(n = Inf)

# Peso de cada casa en cada celda: 1 / (casas de su comunidad), 0 si la casa
# no tiene entrevistas allí. Una fila por celda, una columna por casa.
pesos_casa <- celdas_pred |>
  select(celda, ccaa) |>
  cross_join(tibble(casa = casas)) |>
  left_join(casas_ccaa |> mutate(casa = as.character(casa)), by = c("ccaa", "casa")) |>
  mutate(tiene = replace_na(tiene, 0),
         peso = tiene / sum(tiene), .by = celda) |>
  select(celda, casa, peso) |>
  pivot_wider(names_from = casa, values_from = peso)
stopifnot(identical(pesos_casa$celda, celdas_pred$celda),
          all(abs(rowSums(pesos_casa[, casas]) - 1) < 1e-12))

# Una sola predicción: cada celda repetida con cada casa (celdas x casas
# filas). Después, la media ponderada por casa dentro de cada celda.
nd <- celdas_pred |>
  cross_join(tibble(casa = factor(casas, casas)))
p_nd <- predict(fit, newdata = nd, type = "probs")
w_nd <- pesos_casa |>
  pivot_longer(-celda, names_to = "casa", values_to = "peso") |>
  right_join(nd |> transmute(celda, casa = as.character(casa)), by = c("celda", "casa")) |>
  pull(peso)
p <- rowsum(p_nd * w_nd, nd$celda, reorder = FALSE)
stopifnot(identical(as.integer(rownames(p)), celdas_pred$celda),
          all(abs(rowSums(p) - 1) < 1e-9))

# Participación de cada celda: la media de su posterior en el MRP
part_celda <- posterior |>
  summarise(part = mean(part), .by = celda)

pred_sin_m <- as_tibble(p) |>
  mutate(celda = celdas$celda) |>
  pivot_longer(-celda, names_to = "partido", values_to = "p") |>
  left_join(part_celda, by = "celda")

stopifnot(!anyNA(pred_sin_m))
saveRDS(pred_sin_m, file.path(dir_completo, "pred_sin_m.rds"))

# ---- Un vistazo: ¿cuánto se va el modelo sin M en grupos pequeños? -------------
# Coeficiente más extremo de cada partido (en logit frente al PP)
coef(fit) |>
  as_tibble(rownames = "partido") |>
  pivot_longer(-partido, names_to = "termino", values_to = "coef") |>
  slice_max(abs(coef), n = 1, by = partido) |>
  arrange(desc(abs(coef)))

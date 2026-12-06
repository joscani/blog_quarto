# Figura del voto por edad en Santa Cruz de Tenerife: los dos MRP, antes y después
# de ajustar a los votos reales del 29-N de la provincia.
#
# El ajuste es el de 02_ajuste.R (mismos draws, categorías, máscara de partidos sin
# votos reales y participación homogénea) pero solo con las celdas de la provincia.
# Para el CIS se filtra la tabla de postestratificación a la provincia antes de
# calcular probabilidades (indices_celdas y prob_celdas_draws trabajan celda a celda).
#
# Salidas (en datos/):
#   voto_edad_tenerife.rds         media, p05 y p95 por modelo, momento, nivel y partido
#   ../fig_voto_edad_tenerife.png  la figura del post
#
#   Rscript 2026/12/ajuste-voto-real/04_figura_tenerife.R

library(dplyr)
library(tidyr)
library(ggplot2)

dir_post <- here::here("2026/12/ajuste-voto-real")
dir_datos <- file.path(dir_post, "datos")
source(file.path(dir_post, "00_categorias.R"))

PROV <- "Santa Cruz de Tenerife"
COD <- 38
n_draws <- 200
votos <- readRDS(file.path(dir_datos, "votos_29n_prov.rds"))
resumen <- readRDS(file.path(dir_datos, "resumen_29n_prov.rds")) |>
  filter(provincia == PROV)

# ---- IPF vectorizado (como en 02_ajuste.R) --------------------------------------------
ipf_logit <- function(P, n, g, V, tol = 1e-8, max_iter = 2000) {
  stopifnot(
    nrow(P) == length(n),
    length(g) == length(n),
    ncol(P) == ncol(V),
    all((rowsum(P * n, g) > 0) == (V > 0))
  )
  delta <- matrix(0, nrow(V), ncol(V))
  hay <- V > 0
  for (it in seq_len(max_iter)) {
    Q <- P * exp(delta)[g, ]
    Q <- Q / rowSums(Q)
    m <- rowsum(Q * n, g)
    err <- max(abs(m[hay] / V[hay] - 1))
    if (err < tol) {
      break
    }
    delta[hay] <- delta[hay] + log(V[hay] / m[hay])
  }
  stopifnot(err < tol)
  cat(sprintf("  IPF: %d iteraciones, error relativo máximo %.1e\n", it, err))
  list(Q = Q, delta = delta)
}

# Votos objetivo por fila de grupo (draw x provincia)
objetivo <- function(cats, cods) {
  v <- votos |>
    mutate(categoria = if_else(categoria %in% cats, categoria, "OTROS")) |>
    summarise(votos = sum(votos), .by = c(cod, categoria)) |>
    pivot_wider(id_cols = cod, names_from = categoria, values_from = votos)
  as.matrix(v[match(cods, v$cod), cats])
}

# Resumen por grupo demográfico: proporción de cada partido en el grupo, draw a draw
por_grupo <- function(M, n, draw, celdas, modelo, partic, momento) {
  vars <- c("total", "sexo", "edad", "edu")
  bind_rows(lapply(vars, function(v) {
    nivel <- if (v == "total") {
      rep("Total", nrow(M))
    } else {
      as.character(celdas[[v]])
    }
    s <- rowsum(M * n, paste(draw, nivel, sep = "|"))
    s <- s / rowSums(s)
    k <- do.call(rbind, strsplit(rownames(s), "|", fixed = TRUE))
    as_tibble(s) |>
      mutate(draw = k[, 1], nivel = k[, 2]) |>
      pivot_longer(-c(draw, nivel), names_to = "partido", values_to = "p") |>
      summarise(
        media = mean(p),
        p05 = quantile(p, 0.05),
        p95 = quantile(p, 0.95),
        .by = c(nivel, partido)
      ) |>
      mutate(
        modelo = modelo,
        participacion = partic,
        momento = momento,
        variable = v,
        .before = 1
      )
  }))
}

# ---- MRP del CIS 3584 -------------------------------------------------------------------
source(here::here("2026/11/mrp-preelectoral-cis/00_partidos.R"))
source(here::here("2026/11/mrp-preelectoral-cis/funciones_mrp.R"))
reticulate::use_virtualenv("~/.virtualenvs/r-mrp-numpyro", required = TRUE)
dc <- here::here("2026/11/mrp-preelectoral-cis/datos")
dr <- lee_draws(file.path(dc, "draws_3584_nuts.npz"))
lv <- readRDS(file.path(dc, "celdas_3584.rds"))$lv
pob <- readRDS(file.path(dc, "participacion_3584.rds")) |>
  mutate(across(any_of(c("sexo", "edad", "edu", "rec")), as.character)) |>
  filter(prov == COD)
i <- indices_celdas(pob, lv)
off <- ifelse(mascara_29n()[pob$prov, ] == 1, 0, -20)
d_sel <- round(seq(1, dim(dr$alpha)[1], length.out = n_draws))
pr <- prob_celdas_draws(dr, i, off, d_sel)
D <- length(d_sel)
C <- nrow(pob)
mez <- rep(pob$pi, each = D) * pr$seguro + rep(1 - pob$pi, each = D) * pr$dudoso
dim(mez) <- c(D * C, length(partidos_29n)) # filas: celda lento, draw rápido
colnames(mez) <- partidos_29n
A <- outer(partidos_29n, cats_ajuste, function(a, b) {
  as.numeric(cis_a_cat[a] == b)
}) # J x K
P <- mez %*% A
colnames(P) <- cats_ajuste
fila_c <- rep(seq_len(C), each = D)
celdas <- pob[fila_c, ] |>
  transmute(
    cod = prov,
    N,
    sexo = if_else(sexo == "H", "Hombres", "Mujeres"),
    edad,
    edu
  )
draw_c <- rep(seq_len(D), times = C)
stopifnot(nrow(P) == length(draw_c))
n <- celdas$N * resumen$validos / sum(pob$N) # homogénea: n_c ∝ N_c
g_id <- paste(draw_c, celdas$cod)
g <- match(g_id, unique(g_id))
V <- objetivo(cats_ajuste, rep(COD, D))
P <- mascara_real(P, celdas$cod, votos)
aj <- ipf_logit(P, n, g, V)
cis_edad <- bind_rows(
  por_grupo(P, n, draw_c, celdas, "cis", "homogenea", "antes"),
  por_grupo(aj$Q, n, draw_c, celdas, "cis", "homogenea", "despues")
)
rm(dr, pr, mez, P, celdas)

# ---- MRP multiencuesta (post V) ---------------------------------------------------------
dm <- here::here("2026/11/mrp-multiencuesta/completo/datos")
tab <- readRDS(file.path(dm, "tabla_post_semilla_mn_lr_c24_numpyro.rds")) |>
  filter(provincia == PROV)
post <- readRDS(file.path(
  dm,
  "posterior_celdas_70_semilla_mn_lr_c24_numpyro.rds"
)) |>
  filter(celda %in% tab$celda) |>
  inner_join(
    tab |> select(celda, cod, provincia, ccaa, N, sexo, edad, edu),
    by = "celda"
  ) |>
  a_29n_multi()
d_sel <- round(seq(1, max(post$draw), length.out = n_draws))
post <- post |> filter(draw %in% d_sel)
Pm <- as.matrix(post[, cats_multi])
Pm <- mascara_real(Pm, post$cod, votos)
celdas_m <- post |>
  transmute(
    cod,
    N,
    sexo = as.character(sexo),
    edad = as.character(edad),
    edu = as.character(edu)
  )
n_m <- post$N * resumen$validos / sum(tab$N)
g_id <- paste(post$draw, post$cod)
g <- match(g_id, unique(g_id))
Vm <- objetivo(cats_multi, rep(COD, length(unique(g_id))))
aj_m <- ipf_logit(Pm, n_m, g, Vm)
multi_edad <- bind_rows(
  por_grupo(Pm, n_m, post$draw, celdas_m, "multi", "homogenea", "antes"),
  por_grupo(aj_m$Q, n_m, post$draw, celdas_m, "multi", "homogenea", "despues")
)
rm(post, Pm, celdas_m)

# ---- salida ------------------------------------------------------------------------------
out <- bind_rows(cis_edad, multi_edad)
saveRDS(out, file.path(dir_datos, "voto_edad_tenerife.rds"))

# comprobación: el total de la provincia después del ajuste = votos reales
# (con las categorías de cada modelo: el multiencuesta mete SALF en OTROS)
for (mo in c("cis", "multi")) {
  cats_mo <- if (mo == "cis") cats_ajuste else cats_multi
  t38 <- out |> filter(variable == "total", momento == "despues", modelo == mo)
  real <- votos |>
    filter(cod == COD) |>
    mutate(categoria = if_else(categoria %in% cats_mo, categoria, "OTROS")) |>
    summarise(votos = sum(votos), .by = categoria) |>
    mutate(p = votos / sum(votos))
  stopifnot(
    max(abs(t38$media - real$p[match(t38$partido, real$categoria)])) < 1e-6
  )
}

# ---- figura -----------------------------------------------------------------------------
partidos_fig <- c("PP", "PSOE", "VOX", "CCA", "FRENTES")
niveles_edad <- c("18-20", "21-24", "25-34", "35-44", "45-54", "55-64", "65+")
d <- out |>
  filter(variable == "edad", partido %in% partidos_fig) |>
  mutate(
    edad = factor(nivel, niveles_edad),
    partido = factor(
      partido,
      partidos_fig,
      c("PP", "PSOE", "VOX", "CC", "Frentes")
    ),
    modelo = factor(modelo, c("cis", "multi"), c("CIS 3584", "Multiencuesta")),
    momento = factor(
      momento,
      c("antes", "despues"),
      c("Antes del ajuste", "Ajustado al 29-N")
    ),
    across(c(media, p05, p95), ~ 100 * .x)
  )
stopifnot(!anyNA(d$edad))

colores <- c("CIS 3584" = "#257de0", "Multiencuesta" = "#f47230")
g <- ggplot(
  d,
  aes(edad, media, colour = modelo, group = interaction(modelo, momento))
) +
  geom_ribbon(
    data = filter(d, momento == "Ajustado al 29-N"),
    aes(ymin = p05, ymax = p95, fill = modelo),
    colour = NA,
    alpha = 0.18
  ) +
  geom_line(aes(linetype = momento), linewidth = 0.7) +
  geom_point(data = filter(d, momento == "Ajustado al 29-N"), size = 1.6) +
  facet_wrap(~partido, nrow = 1) +
  scale_colour_manual(values = colores, name = NULL) +
  scale_fill_manual(values = colores, guide = "none") +
  scale_linetype_manual(
    values = c("Antes del ajuste" = "22", "Ajustado al 29-N" = "solid"),
    name = NULL
  ) +
  scale_y_continuous(labels = \(x) paste0(x, " %")) +
  labs(
    x = "Edad",
    y = "Voto (% del voto válido)",
    title = "Voto por edad en Santa Cruz de Tenerife antes y después de ajustar al 29-N",
    subtitle = "Línea discontinua: estimación de cada MRP. Continua: ajustada a los votos reales de la provincia (banda: 90 % de los draws).",
    caption = "Participación igual en todas las edades dentro de la provincia. Votos: recuento provisional sin CERA (votomunicipal.es)."
  ) +
  theme_minimal(base_size = 11) +
  theme(
    legend.position = "top",
    panel.grid.minor = element_blank(),
    panel.grid.major.x = element_blank(),
    axis.text.x = element_text(angle = 45, hjust = 1),
    plot.title.position = "plot"
  )
ggsave(
  file.path(dir_post, "fig_voto_edad_tenerife.png"),
  g,
  width = 10,
  height = 4.6,
  dpi = 200,
  bg = "white"
)
cat("guardados datos/voto_edad_tenerife.rds y fig_voto_edad_tenerife.png\n")
print(as.data.frame(
  out |>
    filter(
      variable == "edad",
      partido %in% c("PP", "PSOE", "VOX", "CCA", "FRENTES")
    ) |>
    mutate(media = round(100 * media, 1)) |>
    pivot_wider(
      id_cols = c(modelo, nivel),
      names_from = c(partido, momento),
      values_from = media
    ) |>
    arrange(modelo, nivel)
))

# Seguir con el blog en el Slimbook (Linux)

Preparado desde el Mac el 8 dic 2026 y actualizado el 28 dic 2026.

- El código está en la rama `slimbook` de GitHub.
- Los datos que no van en git, el proyecto `MRP_article` y la configuración de Claude están en `migracion_slimbook_20261228.tar` (Google Drive, ~5 GB).
- Este `.tar` sustituye a `blog_quarto_datos_20261208.tar`: tiene todo lo de aquel y más.
- Los ajustes antiguos o que ya están en releases no van en el `.tar` (ver al final).

## Antes de empezar

- R 4.6, Quarto 1.11, Python 3.12, `uv`, git y una cadena de compilación de C++ (`build-essential`).
- Para `sf` y los mapas: `libgdal-dev libgeos-dev libproj-dev libudunits2-dev`.
- Unos 12 GB libres en disco.

## Contenido del `.tar`

| Carpeta | Qué es | Dónde va |
|---|---|---|
| `blog_quarto/` | Datos y ajustes fuera de git (incluye `descargas/`, `.Rprofile`, `renv/activate.R`) | Encima del clon, en `~/proyectos/blog_quarto` |
| `MRP_article/` | El artículo completo (no es repo git) | `~/proyectos/MRP_article` |
| `claude/AGENTS.md`, `claude/CLAUDE.md` | Reglas globales de Claude Code | `~/.claude/` |
| `claude/skills/` | 22 skills personales (sin las de ClickHouse ni Idealista) | `~/.claude/skills/` |
| `claude/projects/*_memory/` | Memoria de Claude del blog y de `MRP_article` | `~/.claude/projects/<carpeta>/memory/` |

## Pasos

1. Clona el repo y cambia a la rama:

   ```bash
   mkdir -p ~/proyectos && cd ~/proyectos
   git clone https://github.com/joscani/blog_quarto.git
   cd blog_quarto && git switch slimbook
   ```

2. Descarga `migracion_slimbook_20261228.tar` y `SHA256SUMS_20261228` de la cuenta canadasreche@r-es.org de Google Drive a `~/Descargas`.

3. Comprueba la descarga:

   ```bash
   cd ~/Descargas && sha256sum -c SHA256SUMS_20261228
   ```

4. Extrae todo en `~/proyectos` (crea `MRP_article/` y rellena `blog_quarto/`):

   ```bash
   tar -xf ~/Descargas/migracion_slimbook_20261228.tar -C ~/proyectos
   ```

5. Instala los paquetes de R (`renv.lock` registra 250 paquetes):

   ```bash
   cd ~/proyectos/blog_quarto && Rscript -e 'renv::restore()'
   ```

6. Instala CmdStan 2.40.0, la misma versión que en el Mac. Los ejecutables de Stan se recompilan solos:

   ```bash
   Rscript -e 'cmdstanr::install_cmdstan(version = "2.40.0")'
   ```

7. Crea el entorno de NumPyro con el mismo nombre que en el Mac. Los scripts lo buscan en `~/.virtualenvs/r-mrp-numpyro`:

   ```bash
   uv venv --python 3.12 ~/.virtualenvs/r-mrp-numpyro
   uv pip install --python ~/.virtualenvs/r-mrp-numpyro/bin/python -r 2026/11/requirements-numpyro.txt
   ```

8. Copia la configuración de Claude Code:

   ```bash
   C=~/proyectos/claude
   mkdir -p ~/.claude/skills
   cp $C/AGENTS.md $C/CLAUDE.md ~/.claude/
   cp -R $C/skills/* ~/.claude/skills/
   for p in blog_quarto MRP_article; do
     D=~/.claude/projects/$(echo ~/proyectos/$p | tr '/_' '--')
     mkdir -p "$D" && cp -R $C/projects/${p}_memory "$D/memory"
   done
   rm -rf $C
   ```

   Comprueba el nombre exacto de las carpetas abriendo `claude` una vez en cada proyecto y mirando `~/.claude/projects/`.

9. Prueba que todo carga:

   ```bash
   cd ~/proyectos/blog_quarto
   Rscript -e 'x <- readRDS("2026/11/mrp-multiencuesta/completo/datos/posterior_celdas_70_semilla_mn_lr_c24_numpyro.rds"); print(class(x))'
   quarto render 2026/12/ajuste-voto-real/index.qmd
   ```

## Qué no va en el `.tar`

| Qué | Dónde está |
|---|---|
| `fit_separado_nuts_voto.rds` y `mod_brms_nuts.rds` (posts I-III) | Release `mrp-multiencuesta-datos` |
| `fit_voto_seg.rds`, `posterior_celdas_80.rds` y `voto_seg_numpyro_draws_nuts.npz` (post III) | Release `mrp-multiencuesta-completo` |
| `fit_conjunto*` de `full-bayesian` (sin `_sigma`) | Releases `full-bayesian-29n` y `full-bayesian-29n-vivo` |
| `mod_mrp.rds` de `mrp-raking` | Release `mrp-raking-datos` |
| Otros `posterior_celdas_*` (base, `gp`, `lr`) | Se regeneran con `completo/21_posterior_celdas.R` (~1 min); su ajuste va en el `.tar` o en una release |
| Ajustes y `post_celdas` de `track10/` y `pre1/` (6,4 GB) | Se regeneran con `04_ajusta_*.R` y `05_post_escanos_*.R` (Stan NUTS) |
| `post_celdas_casa_media_*` de los posts I-III, `.npz` de experimentos, `fit_conjunto_sigma`, `draws_falsos_*`, `sintrec/`, `mod_mrp` de `mrp-cis-octubre` (3,0 GB) | Solo en el Mac |
| Scripts de `lphom` del 8 dic | Perdidos (estaban en un scratchpad temporal); `lphom` sí está en `renv.lock` |

## Diferencias con el Mac

- No hace falta `DENO_CERT`: era para la red de la oficina.
- Netlify publica al hacer push a `master`. Fusiona `slimbook` en `master` solo cuando quieras publicar.

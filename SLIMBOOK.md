# Seguir con el blog en el Slimbook (Linux)

Preparado el 8 dic 2026 desde el Mac.

- El código está en la rama `slimbook` de GitHub.
- Los datos y ajustes que no van en git están en `blog_quarto_datos_20261208.tar` (Google Drive, 4,5 GB).
- Los ajustes antiguos o que ya están en releases no van en el `.tar` (ver al final).

## Antes de empezar

- R 4.6, Quarto 1.11, Python 3.12, `uv`, git y una cadena de compilación de C++ (`build-essential`).
- Unos 10 GB libres en disco.

## Pasos

1. Clona el repo y cambia a la rama:

   ```bash
   mkdir -p ~/proyectos && cd ~/proyectos
   git clone https://github.com/joscani/blog_quarto.git
   cd blog_quarto && git switch slimbook
   ```

2. Descarga `blog_quarto_datos_20261208.tar` y `SHA256SUMS` de drive.google.com a `~/Descargas`.

3. Comprueba la descarga:

   ```bash
   cd ~/Descargas && sha256sum -c SHA256SUMS
   ```

4. Extrae los datos dentro del repo:

   ```bash
   tar -xf ~/Descargas/blog_quarto_datos_20261208.tar -C ~/proyectos/blog_quarto
   ```

   El `.tar` trae también `.Rprofile` y `renv/activate.R`, que no están en git.

5. Instala los paquetes de R:

   ```bash
   cd ~/proyectos/blog_quarto && Rscript -e 'renv::restore()'
   ```

6. Instala CmdStan (los ejecutables de Stan del Mac no sirven en Linux; se recompilan solos):

   ```bash
   Rscript -e 'cmdstanr::install_cmdstan()'
   ```

7. Crea el entorno de NumPyro con el mismo nombre que en el Mac. Los scripts lo buscan en `~/.virtualenvs/r-mrp-numpyro`:

   ```bash
   uv venv --python 3.12 ~/.virtualenvs/r-mrp-numpyro
   uv pip install --python ~/.virtualenvs/r-mrp-numpyro/bin/python -r 2026/11/requirements-numpyro.txt
   ```

8. Copia la memoria de Claude Code. El nombre de la carpeta sale de la ruta del repo:

   ```bash
   D=~/.claude/projects/$(echo ~/proyectos/blog_quarto | tr '/_' '--')
   mkdir -p "$D" && mv ~/proyectos/blog_quarto/claude/memory "$D/"
   mv ~/proyectos/blog_quarto/claude/AGENTS.md ~/.claude/AGENTS.md
   ```

   Comprueba el nombre exacto de la carpeta abriendo `claude` una vez en el repo y mirando `~/.claude/projects/`.

9. Prueba que todo carga:

   ```bash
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

Los ficheros de las dos filas de "Se regeneran" y los de las releases se han movido a la Papelera del Mac el 8 dic 2026.

## Diferencias con el Mac

- No hace falta `DENO_CERT`: era para la red de la oficina.
- Netlify publica al hacer push a `master`. Fusiona `slimbook` en `master` solo cuando quieras publicar.

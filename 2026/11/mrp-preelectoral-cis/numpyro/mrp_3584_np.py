# Modelo de voto + simpatía para el preelectoral del CIS (3584) en NumPyro.
#
# Versión simplificada de mrp-multiencuesta/completo/numpyro/mrp_voto_seg_np.py:
#   - una sola encuesta: sin efecto casa ni mes;
#   - todas las entrevistas tienen provincia y seguro/dudoso: sin mezclas;
#   - candidaturas del 29-N (18 categorías, BLANCO aparte); offset -20 donde
#     una candidatura no se presenta (03_celdas.R);
#   - interacción CCAA x recuerdo solo con --con-ccaa-rec (José, 12 nov 2026: no aporta;
#     sd ~0,05 en los datos falsos y 4.788 parámetros);
#   - opcional: ideología en 3 tramos (efecto en eta y en d) si las celdas la traen;
#   - sin_dud = 1 en el .npz: sin la parte de dudosos (modelo de ideología).
#
# Predictor lineal de la celda q (sexo, edad, estudios, recuerdo, CCAA, provincia):
#   eta_q = alpha + mujer * b_mujer + a_edad + a_edu + a_rec + a_ccaa + a_prov
#           [+ a_ccaa_rec] + off
#   seguro: softmax(eta_q);  dudoso: softmax(eta_q + d_q),
#   d_q = b_dud + a_dud_edad + a_dud_rec
# Efectos con suma cero entre niveles (base Q) y centrados entre partidos,
# en forma no centrada. Mismas priors que completo/10_datos_voto_seg.R.
#
# Uso (desde la raíz del repo):
#   ~/.virtualenvs/r-mrp-numpyro/bin/python -I \
#     2026/11/mrp-preelectoral-cis/numpyro/mrp_3584_np.py --fuente 3582 --modo prueba
# Entrada: datos/celdas_<fuente>.npz.  Salida: datos/draws_<fuente>_<modo><sufijo>.npz

import argparse
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--fuente", default="3582", help="sufijo de datos/celdas_<fuente>.npz: 3584, 3582, falsos, con _ideol si las celdas llevan ideología")
ap.add_argument("--modo", default="prueba", choices=["prueba", "nuts"])
ap.add_argument("--warmup", type=int, default=None)
ap.add_argument("--samples", type=int, default=None)
ap.add_argument("--chains", type=int, default=None)
ap.add_argument("--target-accept", type=float, default=0.9)
ap.add_argument("--con-ccaa-rec", action="store_true",
                help="con la interacción CCAA x recuerdo (quitada por defecto: decisión de José, 12 nov 2026)")
ap.add_argument("--rl", action="store_true",
                help="variante por bloques: recuerdo latente PSOE/SUMAR y PP/VOX (datos de 11_datos_rl.R)")
ap.add_argument("--s-sel", default=None,
                help="con --rl: selección dentro del bloque, 'mu_izq,sd_izq,mu_der,sd_der' (logit de la cuota "
                     "de PSOE y de VOX en el bloque; prior normal, de deriva/02_ajusta.R)")
ap.add_argument("--sin-gp", action="store_true", help="sin el predictor de grupo (está por defecto si las celdas traen ctx)")
ap.add_argument("--sufijo", default="")
args = ap.parse_args()

DIR = "2026/11/mrp-preelectoral-cis/datos"
CHAINS = args.chains or (1 if args.modo == "prueba" else 4)

import jax

jax.config.update("jax_enable_x64", True)
import numpyro

if CHAINS > 1:
    numpyro.set_host_device_count(CHAINS)
import jax.numpy as jnp
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from numpyro.infer.initialization import init_to_median

# ---------------------------------------------------------------- datos ----
z = dict(np.load(f"{DIR}/celdas_{args.fuente}.npz"))
esc = lambda k: float(np.asarray(z[k]).reshape(-1)[0])  # noqa: E731
ent = lambda k: int(np.asarray(z[k]).reshape(-1)[0])  # noqa: E731
i0 = lambda k: z[k].astype(np.int64) - 1  # 1-based de R a 0-based  # noqa: E731

y = z["y"].astype(np.float64)
off = z["off"].astype(np.float64)
N, J = y.shape
n_edad, n_edu, n_rec, n_ccaa, n_prov = (ent(k) for k in ["n_edad", "n_edu", "n_rec", "n_ccaa", "n_prov"])
voto_lv = [str(v) for v in z["voto_lv"]]
edad, edu, rec, ccaa, prov = (i0(k) for k in ["edad", "edu", "rec", "ccaa", "prov"])
ccaa_rec = ccaa * n_rec + rec

# Sin la parte de dudosos si las celdas lo dicen (modelo de ideología, 09_ideologia.R)
SIN_DUD = "sin_dud" in z and ent("sin_dud") == 1
n_niv = dict(edad=n_edad, edu=n_edu, rec=n_rec, ccaa=n_ccaa, prov=n_prov)
if not SIN_DUD:
    n_niv.update(dud_edad=n_edad, dud_rec=n_rec)
if args.con_ccaa_rec:
    n_niv["ccaa_rec"] = n_ccaa * n_rec
# ideología (3 tramos) si las celdas la traen (03_celdas.R con IDEOL=1)
CON_IDEOL = "con_ideol" in z and ent("con_ideol") == 1
if CON_IDEOL:
    n_niv["ideol"] = 3
    if not SIN_DUD:
        n_niv["dud_ideol"] = 3
ideol = (z["ideol"].astype(np.int64) - 1) if CON_IDEOL else np.zeros(N, dtype=np.int64)
# Predictor de grupo (contexto_3584.R, 23 nov 2026): b_np en 18-20 (ctx), b_gp en 21+ (ctx21),
# con pooling entre partidos, como completo/numpyro/mrp_voto_seg_np.py. --sin-gp lo quita.
CON_GP = "ctx" in z and "ctx21" in z and not args.sin_gp
ctx = z["ctx"].astype(np.float64) if CON_GP else np.zeros((N, J))
ctx21 = z["ctx21"].astype(np.float64) if CON_GP else np.zeros((N, J))
assert ctx.shape == (N, J) and ctx21.shape == (N, J)
assert not CON_GP or np.all((ctx == 0) | (ctx21 == 0)), "una fila no puede tener ctx y ctx21"
# Variante por bloques (11_datos_rl.R, 23 nov 2026), como track10/stan/mrp_cis_rl.stan:
# un votante de SUMAR que hoy vota PSOE declara PSOE con prob. m_izq; uno del PP que hoy
# vota VOX declara VOX con m_der. La mezcla verdadera del bloque en la celda es la de la
# tabla (rho). La verosimilitud del voto marginaliza el recuerdo verdadero; a_rec pasa a
# ser el efecto del recuerdo VERDADERO, el que lleva la tabla.
CON_RL = args.rl
# --s-sel (2 dic 2026), como track10/stan/mrp_cis_rld.stan: la mezcla verdadera de la
# MUESTRA ya no es la de la tabla. logit(cuota de PSOE | muestra) = logit(cuota tabla) + s_izq
# (igual con VOX y s_der), con s de deriva/02_ajusta.R (selección del CIS, constante en el
# tiempo). La tabla de posestratificación no cambia.
S_SEL = [float(v) for v in args.s_sel.split(",")] if args.s_sel else None
assert S_SEL is None or (CON_RL and len(S_SEL) == 4), "--s-sel necesita --rl y 4 números"
if CON_RL:
    assert not SIN_DUD and not args.con_ccaa_rec, "--rl: modelo de voto, sin CCAA x recuerdo"
    zr = dict(np.load(f"{DIR}/rl_{args.fuente}.npz"))
    assert zr["rho_i"].shape[0] == N
    RL = {k: (int(np.asarray(v).reshape(-1)[0]) if np.asarray(v).size == 1 else v) for k, v in zr.items()}
    for k in ["gi_fila", "gd_fila", "lat_i", "lat_d"]:
        RL[k] = np.asarray(RL[k]).astype(np.int64)
    for k in ["rho_i", "rho_d", "gi_dice", "gi_bloque", "gd_dice", "gd_bloque"]:
        RL[k] = np.asarray(RL[k]).astype(np.float64)
if CON_RL:
    def bloque_rl(r_a, r_b, j, rho, lat, gf, dice, bl):
        lat = lat == 1
        ia, ib = np.where(lat & (rec == r_a))[0], np.where(lat & (rec == r_b))[0]
        pi = rho / (1.0 + rho)
        return dict(r_a=r_a, r_b=r_b, j=j, ia=ia, ib=ib, gf=gf, dice=jnp.asarray(dice), bl=jnp.asarray(bl),
                    pi_a=jnp.asarray(pi[ia]), pi_g=jnp.asarray(pi[gf]),
                    lg_a=jnp.asarray(np.log(pi[ia] / (1 - pi[ia]))), lg_g=jnp.asarray(np.log(pi[gf] / (1 - pi[gf]))))
    BLOQUES = [
        bloque_rl(RL["r_psoe"], RL["r_sumar"], RL["j_psoe"], RL["rho_i"], RL["lat_i"], RL["gi_fila"], RL["gi_dice"], RL["gi_bloque"]),
        bloque_rl(RL["r_vox"], RL["r_pp"], RL["j_vox"], RL["rho_d"], RL["lat_d"], RL["gd_fila"], RL["gd_dice"], RL["gd_bloque"]),
    ]
SD_PRIOR = dict(
    edad=esc("s_sd_main"), edu=esc("s_sd_main"), rec=esc("s_sd_rec"), ccaa=esc("s_sd_main"),
    prov=esc("s_sd_main"), ccaa_rec=esc("s_sd_int"), dud_edad=esc("s_sd_dud"), dud_rec=esc("s_sd_dud"),
    ideol=esc("s_sd_rec"), dud_ideol=esc("s_sd_dud"),
)


def q_zero_sum(n):
    # base ortonormal (n x n-1) del subespacio de suma cero
    M = np.zeros((n, n - 1))
    M[np.arange(n - 1), np.arange(n - 1)] = 1.0
    M[-1, :] = -1.0
    return np.linalg.qr(M)[0]


Q = {k: jnp.asarray(q_zero_sum(n)) for k, n in n_niv.items()}
Q_J = jnp.asarray(q_zero_sum(J))
ESC = {k: float(np.sqrt(n / (n - 1.0))) for k, n in n_niv.items()}


def centra(a):
    return a - a.mean(axis=-1, keepdims=True)


def efecto(nombre):
    # (n x J): suma 0 entre niveles, escala sd por partido, centrado entre partidos
    n = n_niv[nombre]
    sd = numpyro.sample(f"sd_{nombre}", dist.HalfNormal(SD_PRIOR[nombre]).expand([J]).to_event(1))
    u = numpyro.sample(f"u_{nombre}", dist.Normal(0.0, 1.0).expand([J, n - 1]).to_event(2))
    a = ESC[nombre] * (u @ Q[nombre].T).T * sd[None, :]
    return numpyro.deterministic(f"a_{nombre}", centra(a))


def vector_j(nombre, s):
    u = numpyro.sample(f"u_{nombre}", dist.Normal(0.0, s).expand([J - 1]).to_event(1))
    return numpyro.deterministic(nombre, Q_J @ u)


def lp_bloques(eta, a, REC, DUD):
    # log P(voto | recuerdo declarado) con el recuerdo verdadero marginalizado, y
    # log-verosimilitud del recuerdo declarado dentro del bloque (por grupo g).
    # Solo se recalculan las filas necesarias (23 nov, tarde; antes, 4 softmax sobre
    # todas): las que declaran el partido de más y una fila por grupo.
    m_izq = numpyro.sample("m_izq", dist.Beta(1.0, 1.0))
    m_der = numpyro.sample("m_der", dist.Beta(1.0, 1.0))
    if S_SEL is not None:
        s_sel = (numpyro.sample("s_izq", dist.Normal(S_SEL[0], S_SEL[1])),
                 numpyro.sample("s_der", dist.Normal(S_SEL[2], S_SEL[3])))
    lp = jax.nn.log_softmax(eta)
    ll_dice = 0.0

    def th_con(idx, r):  # P(voto) de las filas idx si su recuerdo verdadero fuera r
        sin = eta[idx] - a["rec"][REC[idx]] - DUD[idx][:, None] * a["dud_rec"][REC[idx]]
        return jax.nn.softmax(sin + a["rec"][r][None, :] + DUD[idx][:, None] * a["dud_rec"][r][None, :])

    for k, (b, m) in enumerate(((BLOQUES[0], m_izq), (BLOQUES[1], m_der))):
        j = b["j"]
        # pi = cuota del partido "de menos" (SUMAR, PP); s va sobre el "de más" (PSOE, VOX)
        if S_SEL is None:
            pi, pi_g = b["pi_a"], b["pi_g"]
        else:
            pi, pi_g = jax.nn.sigmoid(b["lg_a"] - s_sel[k]), jax.nn.sigmoid(b["lg_g"] - s_sel[k])
        # declara r_a: verdaderos r_a, más los r_b que votan j y lo declaran
        tb_j = th_con(b["ia"], b["r_b"])[:, j]
        p_a = (1 - pi)[:, None] * jnp.exp(lp[b["ia"]])
        p_a = p_a.at[:, j].add(pi * m * tb_j)
        lp = lp.at[b["ia"]].set(jnp.log(p_a) - jnp.log((1 - pi) + pi * m * tb_j)[:, None])
        # declara r_b: verdaderos r_b, menos los que votan j y declaran r_a
        lpb = lp[b["ib"]]
        Zb = jnp.log1p(-m * jnp.exp(lpb[:, j]))
        lp = lp.at[b["ib"]].set(lpb.at[:, j].add(jnp.log1p(-m)) - Zb[:, None])
        # P(declara r_a | bloque, g) = (1 - pi) + pi * m * P(vota j | verdadero r_b)
        tg = th_con(b["gf"], b["r_b"])[:, j]
        q = (1 - pi_g) + pi_g * m * tg
        ll_dice = ll_dice + jnp.sum(b["dice"] * jnp.log(q) + (b["bl"] - b["dice"]) * jnp.log1p(-q))
    numpyro.factor("ll_dice", ll_dice)
    return lp


def model(Y, MUJER, OFF, EDAD, EDU, REC, CCAA, PROV, CCAA_REC, DUD, IDEOL, CTX, CTX21):
    alpha = vector_j("alpha", esc("s_alpha"))
    b_mujer = vector_j("b_mujer", esc("s_b_mujer"))
    a = {k: efecto(k) for k in n_niv}
    eta = (alpha[None, :] + MUJER[:, None] * b_mujer[None, :] + a["edad"][EDAD] + a["edu"][EDU]
           + a["rec"][REC] + a["ccaa"][CCAA] + a["prov"][PROV] + OFF)
    if "ccaa_rec" in a:
        eta = eta + a["ccaa_rec"][CCAA_REC]
    if CON_IDEOL:
        eta = eta + a["ideol"][IDEOL]
    if CON_GP:
        mu_np = numpyro.sample("mu_np", dist.Normal(0.0, 1.0))
        sd_np = numpyro.sample("sd_np", dist.HalfNormal(0.5))
        z_np = numpyro.sample("z_np", dist.Normal(0.0, 1.0).expand([J]).to_event(1))
        b_np = numpyro.deterministic("b_np", mu_np + sd_np * z_np)
        mu_gp = numpyro.sample("mu_gp", dist.Normal(0.0, 1.0))
        sd_gp = numpyro.sample("sd_gp", dist.HalfNormal(0.5))
        z_gp = numpyro.sample("z_gp", dist.Normal(0.0, 1.0).expand([J]).to_event(1))
        b_gp = numpyro.deterministic("b_gp", mu_gp + sd_gp * z_gp)
        eta = eta + CTX * b_np[None, :] + CTX21 * b_gp[None, :]
    if not SIN_DUD:
        b_dud = vector_j("b_dud", esc("s_b_dud"))
        d = b_dud[None, :] + a["dud_edad"][EDAD] + a["dud_rec"][REC]
        if CON_IDEOL:
            d = d + a["dud_ideol"][IDEOL]
        eta = eta + DUD[:, None] * d
    lp = lp_bloques(eta, a, REC, DUD) if CON_RL else jax.nn.log_softmax(eta)
    numpyro.factor("ll", jnp.sum(Y * lp))


ji = lambda v: jnp.asarray(v, jnp.int32)  # noqa: E731
datos = dict(
    Y=jnp.asarray(y), MUJER=jnp.asarray(z["mujer"].astype(float)), OFF=jnp.asarray(off),
    EDAD=ji(edad), EDU=ji(edu), REC=ji(rec), CCAA=ji(ccaa), PROV=ji(prov), CCAA_REC=ji(ccaa_rec),
    DUD=jnp.asarray(z["dud"].astype(float)), IDEOL=ji(ideol),
    CTX=jnp.asarray(ctx), CTX21=jnp.asarray(ctx21),
)

warmup = args.warmup or (150 if args.modo == "prueba" else 1000)
samples = args.samples or (150 if args.modo == "prueba" else 1000)
print(f"fuente: {args.fuente}  modo: {args.modo}  celdas: {N}  entrevistas: {int(y.sum())}  J: {J}")
print(f"efectos: {list(n_niv)}  predictor de grupo: {CON_GP}  bloques (recuerdo latente): {CON_RL}  selección s: {S_SEL}")
print(f"iteraciones: {warmup} + {samples}, {CHAINS} cadena(s), target_accept_prob {args.target_accept}",
      flush=True)

mcmc = MCMC(
    NUTS(model, target_accept_prob=args.target_accept, max_tree_depth=8, init_strategy=init_to_median()),
    num_warmup=warmup, num_samples=samples, num_chains=CHAINS, progress_bar=True,
)
t0 = time.time()
print("inicio:", time.strftime("%H:%M:%S"), flush=True)
mcmc.run(jax.random.PRNGKey(2029), **datos, extra_fields=("num_steps", "diverging"))
jax.block_until_ready(mcmc.get_samples())
minutos = (time.time() - t0) / 60
ex = mcmc.get_extra_fields()
print(f"\nfin: {time.strftime('%H:%M:%S')}  minutos (compilación incluida): {minutos:.1f}")
print(f"divergencias: {int(ex['diverging'].sum())} de {CHAINS * samples}")
print(f"pasos por iteración: mediana {int(np.median(ex['num_steps']))}, "
      f"en el tope (255): {int((ex['num_steps'] >= 255).sum())}")

s = mcmc.get_samples(group_by_chain=True)
guardar = ["alpha", "b_mujer"] + ([] if SIN_DUD else ["b_dud"]) + [f"a_{k}" for k in n_niv] + [f"sd_{k}" for k in n_niv]
if CON_RL:
    guardar += ["m_izq", "m_der"] + ([] if S_SEL is None else ["s_izq", "s_der"])
if CON_GP:
    guardar += ["b_np", "mu_np", "sd_np", "b_gp", "mu_gp", "sd_gp"]
flat = {k: np.asarray(s[k]).reshape((-1,) + s[k].shape[2:]) for k in guardar}
f_out = f"{DIR}/draws_{args.fuente}_{args.modo}{args.sufijo}.npz"
np.savez_compressed(
    f_out, **flat, num_steps=np.asarray(ex["num_steps"]), diverging=np.asarray(ex["diverging"]),
    voto_lv=np.asarray(voto_lv), minutos=minutos, n_chains=CHAINS,
)
print(f"guardado {f_out}", flush=True)

if CHAINS > 1:
    try:
        import arviz as az

        idata = az.from_dict({"posterior": {k: np.asarray(s[k]) for k in guardar}})
        sm = az.summary(idata, kind="diagnostics", round_to="none")
        print(f"Rhat máx: {sm['r_hat'].max():.3f}  ESS bulk mín: {sm['ess_bulk'].min():.0f}")
    except Exception as e:  # noqa: BLE001
        print("(diagnóstico de arviz falló:", repr(e), ")")

muestra = ["PP", "PSOE", "VOX"] if "PP" in voto_lv else voto_lv[:3]
print(f"\n== sd por efecto (media posterior, {' / '.join(muestra)}) ==")
for k in n_niv:
    v = flat[f"sd_{k}"].mean(0)
    print(f"{k:>9}: " + " / ".join(f"{v[voto_lv.index(p)]:.2f}" for p in muestra))

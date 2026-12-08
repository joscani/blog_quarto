// Recuerdo latente dentro de los bloques + deriva del CIS (tracking 40dB Día 10).
// Variante de mrp_cis_rl.stan: la mezcla verdadera de la muestra dentro del
// bloque ya no es la de la tabla, sino logit(pi_muestra) = logit(pi_pob) + s
// (selección de la casa). La deriva que implica el recuerdo falso (m), en
// logit de la cuota declarada, lleva una prior centrada en la deriva del CIS
// entre sep 2023 (3420) y 2026 (track10/11_deriva_cis.R). El hueco declarado
// - 23-J se reparte entre selección (s) y recuerdo falso (m).
// Lo que sigue es la cabecera de mrp_cis_rl.stan:
// Es stan/mrp_cis.stan con una capa de medida sobre el recuerdo declarado:
//   - un votante de SUMAR del 23-J que hoy vota PSOE declara "PSOE" con
//     probabilidad m_izq; uno del PP que hoy vota VOX declara "VOX" con m_der;
//   - en cada celda (prov x sexo x edad x edu), la mezcla verdadera
//     PSOE/SUMAR y VOX/PP de la muestra es la de la tabla de población
//     (rho = N_SUMAR / N_PSOE, rho_d = N_PP / N_VOX). Es el supuesto que
//     identifica m: todo el hueco dentro del bloque es recuerdo falso.
// La verosimilitud del voto de cada fila marginaliza el recuerdo verdadero.
// a_rec y a_ccaa_rec pasan a ser efectos del recuerdo VERDADERO, que es el
// que lleva la tabla de postestratificación.
// La participación sigue con el recuerdo declarado (sin cambios).

functions {
  // resta a cada fila su media: en cada nivel, el efecto suma 0 entre partidos
  matrix centra(matrix a) {
    int J = cols(a);
    return a - rep_matrix(a * rep_vector(1.0 / J, J), J);
  }

  // delta tal que sum(N * inv_logit(eta + delta)) = obj * sum(N), por Newton.
  // La función es creciente en delta: converge en pocas iteraciones.
  real calibra(vector eta, vector N, real obj) {
    real delta = 0;
    for (it in 1:50) {
      vector[rows(eta)] p = inv_logit(eta + delta);
      real f = dot_product(N, p) / sum(N) - obj;
      real df = dot_product(N, p .* (1 - p)) / sum(N);
      delta -= f / df;
      if (abs(f) < 1e-10) break;
    }
    return delta;
  }

  // probabilidades de voto válido en una celda de población, con ceros
  // exactos fuera del territorio de cada partido
  row_vector prob_valida(row_vector eta, row_vector mascara) {
    vector[cols(eta)] p = softmax(eta') .* mascara';
    return (p / sum(p))';
  }
}

data {
  int<lower=0, upper=1> prior_only;    // 1 = muestrear solo del prior
  int<lower=0, upper=1> sd_exponencial;
  real<lower=0> s_alpha;
  real<lower=0> s_sd_rec;
  real<lower=0> s_sd_main;
  real<lower=0> s_sd_int;
  int<lower=1> N;                       // celdas de la muestra
  int<lower=2> J;                       // partidos
  array[N, J] int<lower=0> y;           // votos por celda y partido
  vector[N] mujer;                      // 1 = mujer

  int<lower=1> n_mes;
  int<lower=1> n_edad;
  int<lower=1> n_edu;
  int<lower=1> n_rec;
  int<lower=1> n_ccaa;
  int<lower=1> n_prov;
  array[N] int<lower=1, upper=n_mes> mes;
  array[N] int<lower=1, upper=n_edad> edad;
  array[N] int<lower=1, upper=n_edu> edu;
  array[N] int<lower=1, upper=n_rec> rec;
  array[N] int<lower=1, upper=n_ccaa> ccaa;
  array[N] int<lower=1, upper=n_prov> prov;
  matrix[N, J] off;                     // 0 en su territorio, -20 fuera

  // Participación: celdas con n entrevistas y k que dicen "10"
  int<lower=0, upper=1> con_part;
  int<lower=0> NT;
  array[NT] int<lower=1> t_n;
  array[NT] int<lower=0> t_k;
  vector[NT] t_mujer;
  array[NT] int<lower=1, upper=n_mes> t_mes;
  array[NT] int<lower=1, upper=n_edad> t_edad;
  array[NT] int<lower=1, upper=n_edu> t_edu;
  array[NT] int<lower=1, upper=n_rec> t_rec;
  array[NT] int<lower=1, upper=n_ccaa> t_ccaa;
  array[NT] int<lower=1, upper=n_prov> t_prov;
  real<lower=0, upper=1> part_obj;      // participación total a la que se calibra

  // Postestratificación (último mes, si votara todo el mundo)
  int<lower=1> P;
  vector<lower=0>[P] P_N;
  vector[P] P_mujer;
  array[P] int<lower=1, upper=n_edad> P_edad;
  array[P] int<lower=1, upper=n_edu> P_edu;
  array[P] int<lower=1, upper=n_rec> P_rec;
  array[P] int<lower=1, upper=n_ccaa> P_ccaa;
  array[P] int<lower=1, upper=n_prov> P_prov;
  matrix<lower=0, upper=1>[P, J] P_mascara;
  int<lower=1, upper=n_mes> mes_post;

  // Recuerdo latente
  int<lower=1, upper=n_rec> r_psoe;
  int<lower=1, upper=n_rec> r_sumar;
  int<lower=1, upper=n_rec> r_pp;
  int<lower=1, upper=n_rec> r_vox;
  int<lower=1, upper=J> j_psoe;
  int<lower=1, upper=J> j_vox;
  vector<lower=0>[N] rho_i;             // N_SUMAR / N_PSOE en la celda de la fila
  vector<lower=0>[N] rho_d;             // N_PP / N_VOX en la celda de la fila
  array[N] int<lower=0, upper=1> lat_i; // 1 = fila del bloque izq con latente
  array[N] int<lower=0, upper=1> lat_d; // 1 = fila del bloque der con latente
                                        // (0 donde VOX no se presentó en 2023)
  // modelo del recuerdo declarado dentro de cada bloque, por celda g
  int<lower=0> G_i;
  array[G_i] int<lower=1, upper=N> gi_fila;  // una fila de la celda (para eta)
  array[G_i] int<lower=0> gi_psoe;      // declaran PSOE
  array[G_i] int<lower=0> gi_bloque;    // declaran PSOE o SUMAR
  int<lower=0> G_d;
  array[G_d] int<lower=1, upper=N> gd_fila;
  array[G_d] int<lower=0> gd_vox;       // declaran VOX
  array[G_d] int<lower=0> gd_bloque;    // declaran VOX o PP
  real<lower=0> a_m;                    // prior beta(a_m, b_m) de m_izq y m_der
  real<lower=0> b_m;
  real d_izq;                           // deriva del CIS (logit) y su sd
  real<lower=0> sd_izq;
  real d_der;
  real<lower=0> sd_der;
}

transformed data {
  array[N] int ccaa_rec;
  for (i in 1:N) {
    ccaa_rec[i] = (ccaa[i] - 1) * n_rec + rec[i];
  }
}

parameters {
  sum_to_zero_vector[J] alpha;
  sum_to_zero_vector[J] b_mujer;

  matrix[n_mes, J] z_mes;
  matrix[n_edad, J] z_edad;
  matrix[n_edu, J] z_edu;
  matrix[n_rec, J] z_rec;
  matrix[n_ccaa, J] z_ccaa;
  matrix[n_prov, J] z_prov;
  matrix[n_ccaa * n_rec, J] z_ccaa_rec;

  vector<lower=0>[J] sd_mes;
  vector<lower=0>[J] sd_edad;
  vector<lower=0>[J] sd_edu;
  vector<lower=0>[J] sd_rec;
  vector<lower=0>[J] sd_ccaa;
  vector<lower=0>[J] sd_prov;
  vector<lower=0>[J] sd_ccaa_rec;

  // Participación: un solo predictor (logit de decir "10"), efectos no centrados
  real alpha_t;
  real b_mujer_t;
  vector[n_mes] z_mes_t;
  vector[n_edad] z_edad_t;
  vector[n_edu] z_edu_t;
  vector[n_rec] z_rec_t;
  vector[n_ccaa] z_ccaa_t;
  vector[n_prov] z_prov_t;
  real<lower=0> sd_mes_t;
  real<lower=0> sd_edad_t;
  real<lower=0> sd_edu_t;
  real<lower=0> sd_rec_t;
  real<lower=0> sd_ccaa_t;
  real<lower=0> sd_prov_t;

  real<lower=0, upper=1> m_izq;
  real<lower=0, upper=1> m_der;
  real s_izq;                           // selección dentro del bloque (logit)
  real s_der;
}

transformed parameters {
  matrix[n_mes, J] a_mes = centra(diag_post_multiply(z_mes, sd_mes));
  matrix[n_edad, J] a_edad = centra(diag_post_multiply(z_edad, sd_edad));
  matrix[n_edu, J] a_edu = centra(diag_post_multiply(z_edu, sd_edu));
  matrix[n_rec, J] a_rec = centra(diag_post_multiply(z_rec, sd_rec));
  matrix[n_ccaa, J] a_ccaa = centra(diag_post_multiply(z_ccaa, sd_ccaa));
  matrix[n_prov, J] a_prov = centra(diag_post_multiply(z_prov, sd_prov));
  matrix[n_ccaa * n_rec, J] a_ccaa_rec = centra(diag_post_multiply(z_ccaa_rec, sd_ccaa_rec));

  vector[n_mes] a_mes_t = sd_mes_t * z_mes_t;
  vector[n_edad] a_edad_t = sd_edad_t * z_edad_t;
  vector[n_edu] a_edu_t = sd_edu_t * z_edu_t;
  vector[n_rec] a_rec_t = sd_rec_t * z_rec_t;
  vector[n_ccaa] a_ccaa_t = sd_ccaa_t * z_ccaa_t;
  vector[n_prov] a_prov_t = sd_prov_t * z_prov_t;
}

model {
  m_izq ~ beta(a_m, b_m);
  m_der ~ beta(a_m, b_m);
  s_izq ~ normal(0, 1);
  s_der ~ normal(0, 1);
  alpha ~ normal(0, s_alpha);
  b_mujer ~ normal(0, 1);
  to_vector(z_mes) ~ std_normal();
  to_vector(z_edad) ~ std_normal();
  to_vector(z_edu) ~ std_normal();
  to_vector(z_rec) ~ std_normal();
  to_vector(z_ccaa) ~ std_normal();
  to_vector(z_prov) ~ std_normal();
  to_vector(z_ccaa_rec) ~ std_normal();
  if (sd_exponencial) {
    sd_mes ~ exponential(1);
    sd_edad ~ exponential(1);
    sd_edu ~ exponential(1);
    sd_rec ~ exponential(1);
    sd_ccaa ~ exponential(1);
    sd_prov ~ exponential(1);
    sd_ccaa_rec ~ exponential(1);
  } else {
    sd_rec ~ normal(0, s_sd_rec);
    sd_mes ~ normal(0, s_sd_main);
    sd_edad ~ normal(0, s_sd_main);
    sd_edu ~ normal(0, s_sd_main);
    sd_ccaa ~ normal(0, s_sd_main);
    sd_prov ~ normal(0, s_sd_main);
    sd_ccaa_rec ~ normal(0, s_sd_int);
  }

  // participación: alpha_t centrado en logit(0,75), cerca del "10" observado
  alpha_t ~ normal(1, 1.5);
  b_mujer_t ~ normal(0, 1);
  z_mes_t ~ std_normal();
  z_edad_t ~ std_normal();
  z_edu_t ~ std_normal();
  z_rec_t ~ std_normal();
  z_ccaa_t ~ std_normal();
  z_prov_t ~ std_normal();
  sd_rec_t ~ normal(0, s_sd_rec);
  sd_mes_t ~ normal(0, s_sd_main);
  sd_edad_t ~ normal(0, s_sd_main);
  sd_edu_t ~ normal(0, s_sd_main);
  sd_ccaa_t ~ normal(0, s_sd_main);
  sd_prov_t ~ normal(0, s_sd_main);

  if (!prior_only && con_part) {
    t_k ~ binomial_logit(t_n, alpha_t + t_mujer * b_mujer_t + a_mes_t[t_mes]
                              + a_edad_t[t_edad] + a_edu_t[t_edu] + a_rec_t[t_rec]
                              + a_ccaa_t[t_ccaa] + a_prov_t[t_prov]);
  }

  if (!prior_only) {
    matrix[N, J] eta = rep_matrix(alpha', N) + mujer * b_mujer'
                       + a_mes[mes] + a_edad[edad] + a_edu[edu]
                       + a_rec[rec] + a_ccaa[ccaa] + a_prov[prov]
                       + a_ccaa_rec[ccaa_rec] + off;
    // eta de cada fila con el recuerdo cambiado al otro del bloque
    matrix[N, J] eta_base = eta - a_rec[rec] - a_ccaa_rec[ccaa_rec];
    for (i in 1:N) {
      if (lat_i[i]) {
        int k_s = (ccaa[i] - 1) * n_rec + r_sumar;
        int k_p = (ccaa[i] - 1) * n_rec + r_psoe;
        vector[J] th_s = softmax((eta_base[i] + a_rec[r_sumar] + a_ccaa_rec[k_s])');
        real pi_s = 1 / (1 + exp(s_izq) / rho_i[i]);
        if (rec[i] == r_psoe) {
          vector[J] th_p = softmax((eta_base[i] + a_rec[r_psoe] + a_ccaa_rec[k_p])');
          vector[J] p = (1 - pi_s) * th_p;
          p[j_psoe] += pi_s * m_izq * th_s[j_psoe];
          y[i] ~ multinomial(p / sum(p));
        } else {
          vector[J] p = th_s;
          p[j_psoe] *= (1 - m_izq);
          y[i] ~ multinomial(p / sum(p));
        }
      } else if (lat_d[i]) {
        int k_pp = (ccaa[i] - 1) * n_rec + r_pp;
        int k_v = (ccaa[i] - 1) * n_rec + r_vox;
        vector[J] th_pp = softmax((eta_base[i] + a_rec[r_pp] + a_ccaa_rec[k_pp])');
        real pi_pp = 1 / (1 + exp(s_der) / rho_d[i]);
        if (rec[i] == r_vox) {
          vector[J] th_v = softmax((eta_base[i] + a_rec[r_vox] + a_ccaa_rec[k_v])');
          vector[J] p = (1 - pi_pp) * th_v;
          p[j_vox] += pi_pp * m_der * th_pp[j_vox];
          y[i] ~ multinomial(p / sum(p));
        } else {
          vector[J] p = th_pp;
          p[j_vox] *= (1 - m_der);
          y[i] ~ multinomial(p / sum(p));
        }
      } else {
        y[i] ~ multinomial_logit(eta[i]');
      }
    }
    real dec_i = 0;
    real base_i = 0;
    real dec_d = 0;
    real base_d = 0;
    // recuerdo declarado dentro del bloque: P(dice PSOE | bloque) =
    // pi_psoe + pi_sumar * m_izq * P(vota PSOE | SUMAR)
    for (g in 1:G_i) {
      int i = gi_fila[g];
      int k_s = (ccaa[i] - 1) * n_rec + r_sumar;
      real th = softmax((eta_base[i] + a_rec[r_sumar] + a_ccaa_rec[k_s])')[j_psoe];
      real pi_s = 1 / (1 + exp(s_izq) / rho_i[i]);
      gi_psoe[g] ~ binomial(gi_bloque[g], (1 - pi_s) + pi_s * m_izq * th);
      real pi_s0 = rho_i[i] / (1 + rho_i[i]);
      dec_i += gi_bloque[g] * ((1 - pi_s0) + pi_s0 * m_izq * th);
      base_i += gi_bloque[g] * (1 - pi_s0);
    }
    // deriva que implica el recuerdo falso (sin selección) ~ deriva del CIS
    (logit(dec_i / sum(gi_bloque)) - logit(base_i / sum(gi_bloque))) ~ normal(d_izq, sd_izq);
    for (g in 1:G_d) {
      int i = gd_fila[g];
      int k_pp = (ccaa[i] - 1) * n_rec + r_pp;
      real th = softmax((eta_base[i] + a_rec[r_pp] + a_ccaa_rec[k_pp])')[j_vox];
      real pi_pp = 1 / (1 + exp(s_der) / rho_d[i]);
      gd_vox[g] ~ binomial(gd_bloque[g], (1 - pi_pp) + pi_pp * m_der * th);
      real pi_pp0 = rho_d[i] / (1 + rho_d[i]);
      dec_d += gd_bloque[g] * ((1 - pi_pp0) + pi_pp0 * m_der * th);
      base_d += gd_bloque[g] * (1 - pi_pp0);
    }
    (logit(dec_d / sum(gd_bloque)) - logit(base_d / sum(gd_bloque))) ~ normal(d_der, sd_der);
  }
}

generated quantities {
  // Voto válido (%) en España según el CIS. Matriz de una fila, para que
  // stan/ajusta_cis.R lea igual este modelo y el antiguo mrp.stan.
  matrix[1, J] v_casa = rep_matrix(0, 1, J);
  // Con participación: votos de cada celda = N * P(votar) * P(partido)
  matrix[1, J] v_part = rep_matrix(0, 1, J);
  // transiciones: % de voto válido de cada recuerdo verdadero (España)
  matrix[n_rec, J] trans = rep_matrix(0, n_rec, J);
  vector[n_rec] n_trans = rep_vector(0, n_rec);
  real part_bruta = 0;                  // % que diría "10", antes de calibrar
  real delta = 0;                       // desplazamiento de la calibración (logit)
  vector[P] p_vota = rep_vector(1, P);
  if (con_part) {
    vector[P] eta_t;
    for (q in 1:P) {
      eta_t[q] = alpha_t + P_mujer[q] * b_mujer_t + a_mes_t[mes_post]
                 + a_edad_t[P_edad[q]] + a_edu_t[P_edu[q]] + a_rec_t[P_rec[q]]
                 + a_ccaa_t[P_ccaa[q]] + a_prov_t[P_prov[q]];
    }
    part_bruta = 100 * dot_product(P_N, inv_logit(eta_t)) / sum(P_N);
    delta = calibra(eta_t, P_N, part_obj);
    p_vota = inv_logit(eta_t + delta);
  }
  for (q in 1:P) {
    row_vector[J] eta_q = alpha' + P_mujer[q] * b_mujer' + a_mes[mes_post]
                          + a_edad[P_edad[q]] + a_edu[P_edu[q]] + a_rec[P_rec[q]]
                          + a_ccaa[P_ccaa[q]] + a_prov[P_prov[q]]
                          + a_ccaa_rec[(P_ccaa[q] - 1) * n_rec + P_rec[q]];
    row_vector[J] pv = prob_valida(eta_q, P_mascara[q]);
    v_casa[1] += P_N[q] * pv;
    v_part[1] += P_N[q] * p_vota[q] * pv;
  }
  v_casa *= 100 / sum(P_N);
  for (q in 1:P) {
    row_vector[J] eta_q = alpha' + P_mujer[q] * b_mujer' + a_mes[mes_post]
                          + a_edad[P_edad[q]] + a_edu[P_edu[q]] + a_rec[P_rec[q]]
                          + a_ccaa[P_ccaa[q]] + a_prov[P_prov[q]]
                          + a_ccaa_rec[(P_ccaa[q] - 1) * n_rec + P_rec[q]];
    trans[P_rec[q]] += P_N[q] * prob_valida(eta_q, P_mascara[q]);
    n_trans[P_rec[q]] += P_N[q];
  }
  for (r in 1:n_rec) {
    trans[r] *= 100 / n_trans[r];
  }
  v_part *= 100 / sum(P_N .* p_vota);

  vector[prior_only ? N : 0] p_max;
  if (prior_only) {
    for (i in 1:N) {
      row_vector[J] eta_i = alpha' + mujer[i] * b_mujer' + a_mes[mes[i]]
                            + a_edad[edad[i]] + a_edu[edu[i]] + a_rec[rec[i]]
                            + a_ccaa[ccaa[i]] + a_prov[prov[i]]
                            + a_ccaa_rec[ccaa_rec[i]] + off[i];
      p_max[i] = max(softmax(eta_i'));
    }
  }
}

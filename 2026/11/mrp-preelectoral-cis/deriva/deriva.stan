// Deriva del recuerdo declarado del 23-J dentro de un bloque, en los estudios del CIS.
//   logit(cuota declarada_k) = logit(cuota del 23-J) + s + d(t_k) + ruido
// s: selección (quién contesta al CIS), constante en el tiempo.
// d(t): deriva por mal recuerdo, paseo aleatorio mensual con d(0) = 0.
// Ruido: error muestral (se_k, dado) + tau (diferencias entre estudios).
// Un modelo por bloque, los dos a la vez y sin compartir parámetros.
data {
  int<lower=1> K;                        // estudios usados en el ajuste
  int<lower=2> M;                        // puntos de la rejilla mensual: meses 0..M-1
  array[K] int<lower=1, upper=M - 1> m0; // mes de la rejilla por debajo de t_k (base 1)
  array[K] int<lower=2, upper=M> m1;     // m0 + 1
  vector<lower=0, upper=1>[K] w;         // peso del mes siguiente (interpolación lineal)
  matrix[K, 2] y;                        // logit de la cuota declarada
  matrix<lower=0>[K, 2] se;              // su error muestral
  vector[2] L;                           // logit de la cuota del 23-J
  real<lower=0> sd_s;                    // prior de s
  real<lower=0> sd_sigma;                // prior del paso mensual
  real<lower=0> sd_tau;                  // prior del ruido entre estudios
  int<lower=1, upper=M - 1> m0_pred;     // fecha que se quiere predecir
  real<lower=0, upper=1> w_pred;
}
parameters {
  vector[2] s;
  vector<lower=0>[2] sigma;
  vector<lower=0>[2] tau;
  matrix[M - 1, 2] z;
}
transformed parameters {
  matrix[M, 2] d;
  for (b in 1:2) {
    d[1, b] = 0;
    d[2:M, b] = cumulative_sum(sigma[b] * z[, b]);
  }
}
model {
  s ~ normal(0, sd_s);
  sigma ~ normal(0, sd_sigma);
  tau ~ normal(0, sd_tau);
  to_vector(z) ~ std_normal();
  for (b in 1:2) {
    vector[K] dk = (1 - w) .* d[m0, b] + w .* d[m1, b];
    y[, b] ~ normal(L[b] + s[b] + dk, sqrt(square(se[, b]) + square(tau[b])));
  }
}
generated quantities {
  vector[2] d_pred;                      // deriva en la fecha pedida
  vector[2] p_decl_pred;                 // cuota declarada esperada en esa fecha
  vector[2] p_sel;                       // cuota con selección y sin mal recuerdo
  for (b in 1:2) {
    d_pred[b] = (1 - w_pred) * d[m0_pred, b] + w_pred * d[m0_pred + 1, b];
    p_decl_pred[b] = inv_logit(L[b] + s[b] + d_pred[b]);
    p_sel[b] = inv_logit(L[b] + s[b]);
  }
}

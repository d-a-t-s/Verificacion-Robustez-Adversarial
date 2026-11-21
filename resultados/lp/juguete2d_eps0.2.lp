\ Model juguete2d_eps0.2
\ LP format - for model browsing. Use MPS format to capture full model detail.
\ Signature: 0xc798175828080451
Minimize
  t
Subject To
 norma_sup_0: xp_0 - t <= 0.3
 norma_inf_0: - xp_0 - t <= -0.3
 norma_sup_1: xp_1 - t <= 0.1
 norma_inf_1: - xp_1 - t <= -0.1
 lineal1_0: xp_0 - xp_1 - s1_0 = 0
 lineal1_1: xp_0 + xp_1 - s1_1 = 0.5
 lineal2_0: y1_0 - y1_1 - z_0 = 0
 lineal2_1: - y1_0 + y1_1 - z_1 = 0
 relu_inf1_0: - s1_0 + y1_0 >= 0
 relu_no_neg1_0: y1_0 >= 0
 relu_sup_activa1_0: - s1_0 + y1_0 + 0.2 a1_0 <= 0.2
 relu_sup_inactiva1_0: y1_0 - 0.5 a1_0 <= 0
 relu_inf1_1: - s1_1 + y1_1 >= 0
 relu_no_neg1_1: y1_1 >= 0
 relu_sup_activa1_1: - s1_1 + y1_1 + 0.4 a1_1 <= 0.4
 relu_sup_inactiva1_1: y1_1 - 0.3 a1_1 <= 0
 una_clase_adversarial: c_1 = 1
 cambio_1: - z_0 + z_1 - c_1 >= -1
Bounds
 0.1 <= xp_0 <= 0.5
 xp_1 <= 0.3
 t <= 0.2
 -0.2 <= s1_0 <= 0.5
 -0.4 <= s1_1 <= 0.3
 y1_0 <= 0.5
 y1_1 <= 0.3
 -0.3 <= z_0 <= 0.5
 -0.5 <= z_1 <= 0.3
Binaries
 a1_0 a1_1 c_1
End

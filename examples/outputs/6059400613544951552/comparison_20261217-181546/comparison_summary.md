# 6059400613544951552 (Gaia DR4 6059400613544951552): no blend vs blend

- MCMC: preferred model = no blend (Delta BIC = 1982.3, very strong; -2 Delta lnL = 1960.7 in its favour, with 14 vs 17 free parameters). NOT RELIABLE: the blend fit is not at its optimum (see warning).
- DE: preferred model = no blend (Delta BIC = 9033.4); agrees with the MCMC.
- WARNING MCMC: the blend fit has a LOWER likelihood than the no-blend fit (-2 Delta lnL = 1960.7), although the no-blend model is the special case rG = 0 of the blend model: the blend fit did not reach its optimum (local solution or not converged); rerun it before comparing the models.
- WARNING DE: the blend fit has a LOWER likelihood than the no-blend fit (-2 Delta lnL = 9011.7), although the no-blend model is the special case rG = 0 of the blend model: the blend fit did not reach its optimum (local solution or not converged); rerun it before comparing the models.
- WARNING MCMC: the two models found DIFFERENT solutions (t0 = 2457264.3 vs 2457263.1, tE = 47.4 vs 180.3 d; photometric chi2 = 9228.3 vs 8747.7). The fit with the higher photometric chi2 (no blend) is probably in a local minimum: rerun it (more DE iterations or popsize, or the initial-fit start).
- WARNING DE: the two models found DIFFERENT solutions (t0 = 2457264.3 vs 2457238.0, tE = 47.4 vs 533.4 d; photometric chi2 = 9224.6 vs 15336.8). The fit with the higher photometric chi2 (blend = lens light) is probably in a local minimum: rerun it (more DE iterations or popsize, or the initial-fit start).
- WARNING no blend: chain not converged (n_steps / tau_max = 22.9, split-half drift = 0.09 sigma) - treat the errors as indicative.
- WARNING blend = lens light: chain not converged (n_steps / tau_max = 7.5, split-half drift = 1.99 sigma) - treat the errors as indicative.
- no blend: DE vs MCMC: largest pull 1.3 sigma; -lnL(DE) - (-lnL(MCMC best)) = +3.10 (MCMC found a better solution than DE)
- blend = lens light: DE vs MCMC: largest pull 26.8 sigma; -lnL(DE) - (-lnL(MCMC best)) = +3528.61 (MCMC found a better solution than DE)

## MCMC

|                   | no blend                     | blend = lens light           |
|:------------------|:-----------------------------|:-----------------------------|
| run               | PSPL_noblend_20261217-181423 | PSPL_fblend_20261217-181508  |
| chi2 (best)       | 10522.120602489735           | 12482.801232937258           |
| chi2 photometry   | 9228.269714567306            | 8747.684983147667            |
| chi2 astrometry   | 1293.850887922429            | 3735.116249789592            |
| -2lnL             | 12008.370002515421           | 13969.050632962944           |
| k                 | 14                           | 17                           |
| n                 | 1368                         | 1368                         |
| AIC               | 12036.370002515421           | 14003.050632962944           |
| BIC               | 12109.465473889975           | 14091.809419632047           |
| n_steps / tau_max | 22.885961729616987           | 7.527080088413773            |
| split-half drift  | 0.0850034455466488           | 1.994892245178616            |
| acceptance        | 0.3976306334985675           | 0.4051088044022011           |
| walkers removed   | 0                            | 0                            |
| converged         | False                        | False                        |
| t0                | 2457264.2845 -0.0295 +0.0294 | 2457263.0712 -1.5320 +0.5013 |
| u0                | -0.4724 -0.0004 +0.0004      | 0.1528 -0.0052 +0.0134       |
| tE                | 47.3935 -0.0658 +0.0641      | 180.2837 -12.3490 +13.9657   |
| piEN              | 0.3841 -0.0034 +0.0033       | 0.5699 -0.0405 +0.0108       |
| piEE              | -0.0059 -0.0055 +0.0059      | 0.7861 -0.0112 +0.0372       |
| thetaE            | 1.8625 -0.0365 +0.0382       | 0.0472 -0.0274 +0.0766       |
| rG                | --                           | 3.4304 -0.4273 +0.1622       |
| parallax          | 0.2768 -0.0079 +0.0076       | 0.2619 -0.0213 +0.0166       |
| pmra              | -6.2094 -0.0034 +0.0033      | -6.1117 -0.0729 +0.2501      |
| pmdec             | 1.3054 -0.0038 +0.0040       | 1.2425 -0.0124 +0.0070       |
| drac              | -0.0604 -0.0057 +0.0057      | 0.2035 -0.1144 +0.2945       |
| ddec              | 0.0490 -0.0060 +0.0058       | 0.0280 -0.0166 +0.0810       |
| piE               | 0.3842 -0.0034 +0.0033       | 0.9693 -0.0247 +0.0348       |
| mL                | 0.5952 -0.0126 +0.0133       | 0.0059 -0.0033 +0.0098       |
| pi_rel            | 0.7155 -0.0156 +0.0163       | 0.0466 -0.0276 +0.0731       |
| parallax_source   | 0.3428 -0.0079 +0.0076       | 0.3279 -0.0213 +0.0166       |
| distance_source   | 2.9173 -0.0630 +0.0686       | 3.0498 -0.1473 +0.2120       |
| distance_lens     | 0.9449 -0.0155 +0.0159       | 2.6378 -0.3313 +0.1924       |

## DE

|                 | no blend                     | blend = lens light          |
|:----------------|:-----------------------------|:----------------------------|
| run             | PSPL_noblend_20261217-181423 | PSPL_fblend_20261217-181508 |
| success         | False                        | False                       |
| nfev            | 38528                        | 38528                       |
| chi2            | 10528.313302799475           | 19540.014685734568          |
| chi2 photometry | 9224.639720986595            | 15336.798628771201          |
| chi2 astrometry | 1303.6735818128795           | 4203.216056963366           |
| -2lnL           | 12014.562702825158           | 21026.264085760256          |
| k               | 14                           | 17                          |
| n               | 1368                         | 1368                        |
| AIC             | 12042.562702825158           | 21060.264085760256          |
| BIC             | 12115.658174199712           | 21149.02287242936           |
| t0              | 2457264.2736292267           | 2457237.956231547           |
| u0              | -0.4729471562618867          | 0.1245631309858608          |
| tE              | 47.390784345822226           | 533.4021365788169           |
| piEN            | 0.3861214082529876           | 0.5720431557052563          |
| piEE            | -0.0017181127323396828       | 0.7576600923955334          |
| thetaE          | 1.8680883709372682           | 0.09242182524110287         |
| rG              | nan                          | 4.95224253400487            |
| parallax        | 0.2799714729200574           | 0.1386271610294076          |
| pmra            | -6.212815560393884           | -5.963766623882158          |
| pmdec           | 1.3004618090474995           | 1.2771184603625052          |
| drac            | -0.058078423045634375        | 0.6130888699371217          |
| ddec            | 0.049056436855536845         | 0.18745573217889389         |
| piE             | 0.38612523075115324          | 0.9493588297361732          |
| mL              | 0.5940615869844644           | 0.011953810922289823        |
| pi_rel          | 0.7213160532916987           | 0.08774147585297454         |
| parallax_source | 0.3459697283596416           | 0.2046254164689918          |
| distance_source | 2.8904262946395196           | 4.886978447037328           |
| distance_lens   | 0.9369561716195324           | 3.420359918518952           |

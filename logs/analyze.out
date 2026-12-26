| Arm | n | Test loss mean ± std (nats/char) | penalty vs fp (95% CI) | Storage (kilobits) | Train s / run | Diverged |
|---|---|---|---|---|---|---|
| fp | 16 | 1.6187 ± 0.0095 | — | 13148 | 16 | 0 |
| hid | 16 | 1.7195 ± 0.0127 | +0.1008 [+0.0927, +0.1090] | 1808 | 22 | 0 |
| all | 16 | 1.8031 ± 0.0584 | +0.1844 [+0.1530, +0.2158] | 1568 | 22 | 0 |
| attn | 16 | 1.6639 ± 0.0150 | +0.0452 [+0.0360, +0.0543] | 9368 | 19 | 0 |
| mlp | 16 | 1.7306 ± 0.0604 | +0.1119 [+0.0794, +0.1443] | 5588 | 19 | 0 |

Confirmatory (Holm over 2)

| Test | estimate (nats/char) | 95% CI | df | p (raw, one-sided) | p (Holm) | result |
|---|---|---|---|---|---|---|
| T1 all - hid > 0.03 | +0.0836 | [+0.0520, +0.1152] | 16.4 | 0.001185 | 0.002369 | shown: adding the embedding and head costs more than 0.03 |
| T2 abs(attn - mlp) > 0.02 | -0.0667 | [-0.0995, -0.0338] | 16.8 | 0.004043 | 0.004043 | shown: attention-only and MLP-only differ by more than 0.02 |

H1 (T1 and T2): **supported**

Exploratory (uncorrected)

- Penalties against fp: attn +0.0452, mlp +0.1119, hid +0.1008, all +0.1844 nats/char; additivity: attn + mlp - hid = +0.0562.
- Storage: embedding and head ternary saves 240 kilobits (13.3% of the hid model); all ternary arms against fp: hid 13.8%, all 11.9%.

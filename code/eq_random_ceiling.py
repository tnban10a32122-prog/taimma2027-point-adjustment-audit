"""Random-scorer ceiling of the adjusted F1, Eq. (1)-(2) of the paper.
One event of length L = c*N, alarms independent with share q = k/L.
P = 1 / (1 + k(1-c)/(c^2 N)),  R = 1 - exp(-k),  F1 = 2PR/(P+R), maximised over k.
Usage (in code/):  python eq_random_ceiling.py"""
import numpy as np
def ceiling(N, c):
    k = np.linspace(0.01, 20, 20000)
    P = 1 / (1 + k * (1 - c) / (c * c * N)); R = 1 - np.exp(-k)
    return float((2 * P * R / (P + R)).max())
for name, N, c in [('UCR', 20000, 0.01), ('NAB', 4032, 0.10), ('SKAB', 1141, 0.35)]:
    print(f'{name}: N={N}, c={c:.2f} -> random ceiling of adjusted F1 = {ceiling(N, c):.2f}')

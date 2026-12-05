"""Reproduce Table 5 (worked example) of "From Evaluator Reliability to
Evaluator Detectability" (M. Sutton, 2026).

Setting: 1,000 adjudicated items; the primary evaluator R fails on 200.
Verdicts are binary, and the detector D alerts when the secondary judge J
disagrees with R, so Z is the disagreement indicator. With binary verdicts,
J disagrees with R on a failure item exactly when J is correct there, and on
a non-failure item exactly when J is wrong there.

The three evidence conditions:
  E0  : J independent, 10% error on every item
  EK  : J shares R's bias, wrong on 140 of R's 200 failures, 2% elsewhere
  EK' : unrelated defect, 15.6% error on every item (matched accuracy to EK)

Run with:  python reproduce_table5.py   (standard library only)
"""

from math import log2

N_ITEMS = 1000
N_FAIL = 200                     # items where R is wrong (F_R = 1)
N_OK = N_ITEMS - N_FAIL          # items where R is right (F_R = 0)

# Each condition: (P(J wrong | F_R = 1), P(J wrong | F_R = 0))
CONDITIONS = {
    "E0  (J independent)": (0.10, 0.10),
    "EK  (J shares R's bias)": (140 / N_FAIL, 0.02),
    "EK' (unrelated defect)": (0.156, 0.156),
}


def mutual_information(p_alert_fail, p_alert_ok, p_fail):
    """I(F_R; Z) in bits for binary F_R and binary alert Z."""
    joint = {
        (1, 1): p_fail * p_alert_fail,
        (1, 0): p_fail * (1 - p_alert_fail),
        (0, 1): (1 - p_fail) * p_alert_ok,
        (0, 0): (1 - p_fail) * (1 - p_alert_ok),
    }
    p_f = {f: joint[(f, 1)] + joint[(f, 0)] for f in (0, 1)}
    p_z = {z: joint[(1, z)] + joint[(0, z)] for z in (0, 1)}
    return sum(p * log2(p / (p_f[f] * p_z[z]))
               for (f, z), p in joint.items() if p > 0)


def row(j_wrong_fail, j_wrong_ok):
    wrong = j_wrong_fail * N_FAIL + j_wrong_ok * N_OK
    accuracy = 1 - wrong / N_ITEMS
    # R and J agree when both are right (F_R=0, J right) or both wrong
    # (F_R=1, J wrong): binary verdicts.
    agreement = ((1 - j_wrong_ok) * N_OK + j_wrong_fail * N_FAIL) / N_ITEMS
    sensitivity = 1 - j_wrong_fail          # alert on a failure = J right
    false_alert = j_wrong_ok                # alert on a non-failure = J wrong
    youden = sensitivity - false_alert
    mi = mutual_information(sensitivity, false_alert, N_FAIL / N_ITEMS)
    return accuracy, agreement, j_wrong_fail, sensitivity, false_alert, youden, mi


if __name__ == "__main__":
    header = ("Condition", "Acc(J)", "G_RJ", "P(Jwrong|F=1)",
              "Sens", "FAR", "Youden", "I(F;Z) bits")
    print("{:<26}{:>8}{:>8}{:>15}{:>7}{:>7}{:>8}{:>13}".format(*header))
    for name, (wf, wo) in CONDITIONS.items():
        acc, agr, pw, sens, far, yj, mi = row(wf, wo)
        print(f"{name:<26}{acc:>8.1%}{agr:>8.1%}{pw:>15.2f}"
              f"{sens:>7.2f}{far:>7.2f}{yj:>8.2f}{mi:>13.2f}")

import numpy as np

from churnguard.models.evaluate import best_threshold, net_gain

COSTS = {"contact_cost": 5, "customer_value": 100, "save_rate": 0.3}


def test_net_gain_counts_saved_clients_and_contact_costs():
    y = np.array([1, 0, 1, 0])
    proba = np.array([0.9, 0.8, 0.2, 0.1])
    # 2 clients contactés (dont 1 churner sauvé) : 0.3*100*1 - 5*2 = 20
    assert net_gain(y, proba, 0.5, **COSTS) == 20.0


def test_best_threshold_ignores_costly_contacts():
    y = np.array([1, 1, 0, 0, 0, 0])
    proba = np.array([0.9, 0.8, 0.4, 0.3, 0.2, 0.1])
    threshold, gain = best_threshold(y, proba, **COSTS)
    assert threshold > 0.4
    assert gain == net_gain(y, proba, threshold, **COSTS)

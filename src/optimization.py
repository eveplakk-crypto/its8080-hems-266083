"""Home EMS: cost-optimal 24 h battery schedule (Task 11).

Minimises the electricity bill over n = 24 hours,

    min  sum_t  price_t * (import_t - gamma * export_t) * dt,

for a household with PV (max 5 kW), a 10 kWh battery (5 kW charge and
discharge) and a 5 kW grid connection in both directions. Price, PV and
weather are taken as ideal forecasts; only demand is forecast.

Fixed assumptions (stated in the report):
- State of charge: 0.5-9.5 kWh (5-95 %), start at 5 kWh, and the day must end
  with at least 5 kWh (E_T >= E_0). Without the terminal condition the
  optimiser would empty the battery by 23:00 and count the starting charge as
  free energy; it would also start the next day empty.
- Round-trip efficiency 90 % (sqrt(0.9) = 94.9 % each way).
- No simultaneous charging and discharging, and no simultaneous import and
  export: enforced exactly with one binary variable each per hour (MILP).
  With positive prices and losses neither would pay anyway; the binaries make
  it hold for any price.
- Selling price = gamma x spot price, gamma = 0.8: export earns less than
  import costs (retail margin and fees on the export side), so storing PV
  surplus for own use is worth more than selling it.
- PV may be curtailed (needed only if surplus exceeds charging + 5 kW export).

The same function is used with the demand forecast (the plan) and with the
actual demand (perfect foresight). `realised_cost` prices a plan against the
demand that actually occurs: the battery follows the plan within the grid
and SOC limits, and the grid covers the difference.
"""

import numpy as np
import pandas as pd

DT = 1.0                     # hours per step
CAPACITY_KWH = 10.0
P_BATTERY_MAX_KW = 5.0
P_GRID_MAX_KW = 5.0
P_PV_MAX_KW = 5.0
E_MIN_KWH, E_MAX_KWH = 0.5, 9.5
E_INIT_KWH = 5.0
ROUND_TRIP = 0.90
ETA = ROUND_TRIP ** 0.5      # charge and discharge efficiency
GAMMA = 0.8                  # selling price / buying price
SOLVER = "appsi_highs"


def optimise(demand: pd.Series, pv: pd.Series, price: pd.Series,
             gamma: float = GAMMA, e_init: float = E_INIT_KWH,
             terminal: bool = True) -> tuple[pd.DataFrame, float]:
    """Cost-optimal schedule for the hours of `demand` (kW = kWh per hour).

    Returns one row per hour (grid, battery, SOC at the end of the hour, PV
    used) and the planned cost in EUR.
    """
    from pyomo.environ import (Binary, ConcreteModel, Constraint, NonNegativeReals,
                               Objective, RangeSet, SolverFactory, TerminationCondition,
                               Var, minimize, value)

    d, s, p = (np.asarray(x, dtype=float) for x in (demand, pv, price))
    s = np.minimum(s, P_PV_MAX_KW)
    T = len(d)
    m = ConcreteModel()
    m.T = RangeSet(0, T - 1)
    m.S = RangeSet(0, T)
    m.imp = Var(m.T, domain=NonNegativeReals, bounds=(0, P_GRID_MAX_KW))
    m.exp = Var(m.T, domain=NonNegativeReals, bounds=(0, P_GRID_MAX_KW))
    m.ch = Var(m.T, domain=NonNegativeReals, bounds=(0, P_BATTERY_MAX_KW))
    m.dis = Var(m.T, domain=NonNegativeReals, bounds=(0, P_BATTERY_MAX_KW))
    m.curt = Var(m.T, domain=NonNegativeReals)
    m.E = Var(m.S, bounds=(E_MIN_KWH, E_MAX_KWH))
    m.charging = Var(m.T, domain=Binary)     # 1: may charge, 0: may discharge
    m.importing = Var(m.T, domain=Binary)    # 1: may import, 0: may export

    m.obj = Objective(expr=sum(p[t] * (m.imp[t] - gamma * m.exp[t]) * DT for t in m.T),
                      sense=minimize)
    m.balance = Constraint(m.T, rule=lambda m, t:
                           m.imp[t] - m.exp[t] + m.dis[t] - m.ch[t] + s[t] - m.curt[t] == d[t])
    m.curt_max = Constraint(m.T, rule=lambda m, t: m.curt[t] <= s[t])
    m.soc = Constraint(m.T, rule=lambda m, t:
                       m.E[t + 1] == m.E[t] + (ETA * m.ch[t] - m.dis[t] / ETA) * DT)
    m.start = Constraint(expr=m.E[0] == e_init)
    if terminal:
        m.end = Constraint(expr=m.E[T] >= e_init)
    m.only_ch = Constraint(m.T, rule=lambda m, t: m.ch[t] <= P_BATTERY_MAX_KW * m.charging[t])
    m.only_dis = Constraint(m.T, rule=lambda m, t:
                            m.dis[t] <= P_BATTERY_MAX_KW * (1 - m.charging[t]))
    m.only_imp = Constraint(m.T, rule=lambda m, t: m.imp[t] <= P_GRID_MAX_KW * m.importing[t])
    m.only_exp = Constraint(m.T, rule=lambda m, t:
                            m.exp[t] <= P_GRID_MAX_KW * (1 - m.importing[t]))

    result = SolverFactory(SOLVER).solve(m)
    assert result.solver.termination_condition == TerminationCondition.optimal, \
        f"solver: {result.solver.termination_condition}"

    get = lambda var: np.array([value(var[t]) for t in m.T])
    out = pd.DataFrame({
        "demand_kW": d, "pv_kW": s, "price_EUR_per_kWh": p,
        "import_kW": get(m.imp), "export_kW": get(m.exp),
        "charge_kW": get(m.ch), "discharge_kW": get(m.dis),
        "curtailed_kW": get(m.curt),
        "soc_kWh": [value(m.E[t + 1]) for t in m.T],
    }, index=demand.index)
    out["grid_net_kW"] = out["import_kW"] - out["export_kW"]
    out["battery_net_kW"] = out["discharge_kW"] - out["charge_kW"]
    return out.round(9), float(value(m.obj))


def bill(imports: pd.Series, exports: pd.Series, price: pd.Series,
         gamma: float = GAMMA) -> float:
    """Electricity bill in EUR: imports at price, exports at gamma x price."""
    return float((price * (imports - gamma * exports) * DT).sum())


def realised_cost(plan: pd.DataFrame, actual: pd.Series, gamma: float = GAMMA) -> dict:
    """Bill when the plan meets the actual demand, hour by hour.

    A simple real-time controller executes the day-ahead plan:
    - the battery follows the planned charge / discharge power, except that
      it charges less (or discharges more) when the grid import would
      otherwise exceed 5 kW, and it stays within the SOC bounds;
    - the grid takes the remaining difference; PV beyond the 5 kW export
      limit is curtailed;
    - if the day ends below the starting SOC, the missing energy is bought
      back at the 23:00 price (the cost of meeting the terminal condition).
    """
    price = plan["price_EUR_per_kWh"].to_numpy()
    pv, d = plan["pv_kW"].to_numpy(), np.asarray(actual, dtype=float)
    e = E_INIT_KWH
    imports, exports, adjusted = [], [], 0
    for t in range(len(plan)):
        b = plan["charge_kW"].iat[t] - plan["discharge_kW"].iat[t]     # + charge, - discharge
        b = min(b, P_GRID_MAX_KW - (d[t] - pv[t]))                      # import <= 5 kW
        b = max(b, -P_BATTERY_MAX_KW)
        if b >= 0:
            b = min(b, (E_MAX_KWH - e) / (ETA * DT))
            e += ETA * b * DT
        else:
            b = max(b, -(e - E_MIN_KWH) * ETA / DT)
            e += b / ETA * DT
        adjusted += abs(b - (plan["charge_kW"].iat[t] - plan["discharge_kW"].iat[t])) > 1e-6
        net = d[t] - pv[t] + b
        imports.append(max(net, 0.0))
        exports.append(min(max(-net, 0.0), P_GRID_MAX_KW))
    imports, exports = pd.Series(imports, index=plan.index), pd.Series(exports, index=plan.index)
    shortfall = max(E_INIT_KWH - e, 0.0)
    refill = shortfall / ETA * price[-1]
    return {"cost_EUR": bill(imports, exports, plan["price_EUR_per_kWh"], gamma) + refill,
            "import_kWh": float(imports.sum()), "export_kWh": float(exports.sum()),
            "hours_adjusted": int(adjusted), "end_soc_shortfall_kWh": shortfall,
            "max_import_kW": float(imports.max())}


def no_battery_cost(demand: pd.Series, pv: pd.Series, price: pd.Series,
                    gamma: float = GAMMA) -> float:
    """Bill without a battery: the grid covers every hour's net load."""
    net = demand.to_numpy() - np.minimum(pv.to_numpy(), P_PV_MAX_KW)
    return bill(pd.Series(np.clip(net, 0, None)),
                pd.Series(np.clip(-net, 0, P_GRID_MAX_KW)), pd.Series(price.to_numpy()), gamma)

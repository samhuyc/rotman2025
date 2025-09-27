import time
import requests
import pandas as pd
import numpy as np
import re
import math
import pulp
from typing import List, Tuple

BASE_URL = "http://localhost:9999"
API_KEY = {"X-API-Key": "Kevin"}

def _get(session, path, timeout=5):
    r = session.get(f"{BASE_URL}{path}", timeout=timeout)
    r.raise_for_status()
    return r.json()

def get_tick(session): 
    return int(_get(session, "/v1/case")["tick"])

def get_news(session):
    raw = _get(session, "/v1/news")
    if not isinstance(raw, list):
        raise ValueError("/v1/news returned unexpected format")

    # Keep only odd news_id entries !!!!!!
    odd_news = [n for n in raw if int(n.get("news_id", 0)) % 2 == 1]

    odd_news.sort(key=lambda x: int(x.get("news_id", 0)), reverse=True)
    n = odd_news[0]
    nid = int(n.get("news_id", 0))
    body = n.get("body", "")
    vol = None

    # Special handling for news_id == 1 (different sentence structure)
    if nid == 1:
        # look for "realized volatility is <number>%"
        m = re.search(r"realized volatility is\s*(\d+(?:\.\d+)?)%", body)
        if m:
            vol = float(m.group(1))
    else:
        # Two possible formats based on examples:
        # 1) "...this week will be 22%" -> single value
        # 2) "...next week will be between 18% and 23%" -> range -> take midpoint 
        # (this actually wont happen)

        # try single percentage first
        m_single = re.search(r"will be\s*(\d+(?:\.\d+)?)%", body)
        if m_single:
            vol = float(m_single.group(1))
        else:
            # try range "between X% and Y%"
            m_range = re.search(r"between\s*(\d+(?:\.\d+)?)%\s*and\s*(\d+(?:\.\d+)?)%", body)
            if m_range:
                a = float(m_range.group(1))
                b = float(m_range.group(2))
                vol = (a + b) / 2.0

    return vol
    
def get_book(session, ticker):
    return _get(session, f"/v1/securities/book?ticker={ticker}")

def MarketUpdate(session):
    """
    Returns a dict: { 'RTM': (bid, ask), 'RTM48C': (bid, ask), ..., 'RTM52P': (bid, ask) }
    All values are ANON best bid/ask (NaN if missing on a side).
    """
    def _anon_best_bid_ask(book):
        bids = [b["price"] for b in book.get("bids", []) if b.get("trader_id") == "ANON"]
        asks = [a["price"] for a in book.get("asks", []) if a.get("trader_id") == "ANON"]
        best_bid = max(bids) if bids else np.nan
        best_ask = min(asks) if asks else np.nan
        return best_bid, best_ask
    
    tickers = ["RTM"] + [f"RTM{k}{cp}" for k in range(48, 53) for cp in ("C", "P")]
    out = {}
    for t in tickers:
        book = get_book(session, t)
        out[t] = _anon_best_bid_ask(book)
    return out

def TraderUpdate(session):
    """
    Returns a dict of current positions: { 'RTM': 4, 'RTM48C': -10, ... }
    """
    securities = _get(session, "/v1/securities")
    positions = {}
    for sec in securities:
        positions[sec['ticker']] = sec['position']
    return positions


def _norm_cdf(x):
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def bs_price(S, K, T_tick, vol_ann, option_type="call"):
    # convert vol percent to decimal annualized vol
    sigma = float(vol_ann) / 100.0

    # time to expiry in months fraction = (300 - T_tick)/300
    months_frac = (300.0 - float(T_tick)) / 300.0
    # convert months to years: 12 months in a year
    T_years = months_frac / 12.0

    if T_years <= 0:
        if option_type == "call":
            return max(0.0, S - K)
        else:
            return max(0.0, K - S)

    # Black-Scholes with r=0
    sqrtT = math.sqrt(T_years)
    d1 = (math.log(S / K) + 0.5 * sigma * sigma * T_years) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT

    N_d1 = _norm_cdf(d1)
    N_d2 = _norm_cdf(d2)

    if option_type == "call":
        price = S * N_d1 - K * N_d2
    else:
        # put-call parity with r=0: P = C - S + K
        call = S * N_d1 - K * N_d2
        price = call - S + K

    return price

def bs_delta(S, K, T_tick, vol_ann, option_type="call"):
    # convert vol percent to decimal annualized vol
    sigma = float(vol_ann) / 100.0

    # time to expiry in months fraction = (300 - T_tick)/300
    months_frac = (300.0 - float(T_tick)) / 300.0
    T_years = months_frac / 12.0

    if T_years <= 0 or sigma == 0:
        # At expiry, delta is indicator(S>K) for calls, -indicator(S<K) for puts
        if option_type == "call":
            return 1.0 if S > K else 0.0
        else:
            return -1.0 if S < K else 0.0

    sqrtT = math.sqrt(T_years)
    d1 = (math.log(S / K) + 0.5 * sigma * sigma * T_years) / (sigma * sqrtT)
    N_d1 = _norm_cdf(d1)

    if option_type == "call":
        return N_d1
    else:
        # put delta = N(d1) - 1
        return N_d1 - 1.0


def ProcessMarket(session, tickers, ob, T, VOL, TRANSACT, OFFSET=0):
    # get the current market maker quotes for each products
    snap = MarketUpdate(session)
    for t in tickers:
        bid, ask = snap.get(t, (np.nan, np.nan))
        ob.loc[T, f"bid_{t}"] = bid
        ob.loc[T, f"ask_{t}"] = ask

    # calculate the theoretical value for each options based on RTM midprice
    RTM_bid = ob.loc[T, f"bid_RTM"]
    RTM_ask = ob.loc[T, f"ask_RTM"]
    S = (RTM_bid + RTM_ask) / 2.0

    theos = {}
    delta = {}
    edge = {}

    for k in range(48, 53):
        for cp in ("call", "put"):
            K = float(k)
            ticker = f"RTM{k}{'C' if cp=='call' else 'P'}"
            
            # Calculate theoretical price
            theo = bs_price(S, K, T, VOL, option_type=cp)
            theos[ticker] = theo
            
            # Calculate delta
            delta[ticker] = bs_delta(S, K, T, VOL, option_type=cp)
            
            # Calculate edge
            option_bid = ob.loc[T, f"bid_{ticker}"]
            option_ask = ob.loc[T, f"ask_{ticker}"]
            
            buy_edge = theo - option_ask - TRANSACT
            # buy_edge -= OFFSET if buy_edge > 0 else 0
            sell_edge = option_bid - theo - TRANSACT
            # sell_edge -= OFFSET if sell_edge > 0 else 0

            edge[ticker] = (buy_edge, sell_edge)
    
    return theos, delta, edge



def solve_trading_ilp(
    E: List[float],
    P: List[int],
    max_qty_per_leg: int = 100,
    gross_limit: int = 2500,
    net_total_cap: int = 1000,
    per_instrument_cap = None,  # set None to disable per-instrument cap
) -> Tuple[List[int], List[int], float]:
    """
    Maximize total edge subject to:
      - V is 20-dim nonneg integer vector of buys/sells: [buy_0, sell_0, ..., buy_9, sell_9]
      - Mutual exclusion per contract: at most one of buy_i, sell_i > 0
      - V' (length-10) where V'_i = buy_i - sell_i
      - Gross limit: sum_i |V'_i + P_i| <= gross_limit
      - Net (portfolio-wide): |sum_i (V'_i + P_i)| <= net_total_cap
      - Optional per-instrument cap: |V'_i + P_i| <= per_instrument_cap for all i

    Returns:
      V (length 20), Vprime (length 10), objective value
    """
    assert len(E) == 20, "E must be length 20 (buy/sell per 10 contracts)."
    assert len(P) == 10, "P must be length 10 (one per contract)."

    N = 10
    M = max_qty_per_leg

    m = pulp.LpProblem("TradingEdgeOptimization", pulp.LpMaximize)

    # Decision vars
    buy  = [pulp.LpVariable(f"buy_{i}",  lowBound=0, upBound=M, cat=pulp.LpInteger) for i in range(N)]
    sell = [pulp.LpVariable(f"sell_{i}", lowBound=0, upBound=M, cat=pulp.LpInteger) for i in range(N)]
    y    = [pulp.LpVariable(f"dir_{i}",  lowBound=0, upBound=1, cat=pulp.LpBinary)  for i in range(N)]  # direction
    vprime = [pulp.LpVariable(f"vprime_{i}", lowBound=-M, upBound=M, cat=pulp.LpInteger) for i in range(N)]

    # Abs-value helpers for |V'_i + P_i|
    a = [pulp.LpVariable(f"abs_final_{i}", lowBound=0, cat=pulp.LpContinuous) for i in range(N)]

    # Objective
    m += pulp.lpSum(E[2*i] * buy[i] + E[2*i + 1] * sell[i] for i in range(N))

    # Mapping V' = buy - sell
    for i in range(N):
        m += vprime[i] == buy[i] - sell[i]

    # Mutual exclusion: at most one direction can be active per contract
    for i in range(N):
        m += buy[i]  <= M * y[i]
        m += sell[i] <= M * (1 - y[i])

    # Linearize |V'_i + P_i| with a_i
    for i in range(N):
        final_i = vprime[i] + P[i]
        m += a[i] >=  final_i
        m += a[i] >= -final_i

    # Gross position limit
    m += pulp.lpSum(a) <= gross_limit

    # Net (portfolio-wide) position limit
    total_final = pulp.lpSum(vprime[i] + P[i] for i in range(N))
    m += total_final <=  net_total_cap
    m += total_final >= -net_total_cap

    # Solve
    m.solve(pulp.PULP_CBC_CMD(msg=False))

    # Extract solution
    V = [0]*10
    for i in range(N):
        V[i] += int(pulp.value(buy[i]) or 0) - int(pulp.value(sell[i]) or 0)
    Vprime = [int(pulp.value(vprime[i]) or 0) for i in range(N)]
    obj_value = float(pulp.value(m.objective))

    return Vprime, [Vprime[i] + P[i] for i in range(10)], obj_value


def solve_trading_ilp_advanced(
    E: List[float],
    P: List[int],
    max_qty_per_leg: int = 100,
    gross_limit: int = 2500,
    net_total_cap: int = 1000,
    per_instrument_cap = None,  # set None to disable per-instrument cap
    # --- new delta-regularization knobs ---
    D = None,           # length-10 sensitivity vector
    delta_tolerance: float = 500.0,            # hinge starts after this absolute exposure
    delta_penalty_weight: float = 1.0,         # weight on the hinge penalty
    hard_delta_cap: bool = False               # if True, also enforce |(V'+P)·D| <= delta_tolerance
) -> Tuple[List[int], List[int], float]:
    """
    Maximize:
        sum(E * V) - delta_penalty_weight * max( |(V'+P)·D| - delta_tolerance, 0 )

    Subject to:
      - V is 20-dim nonneg integer vector of buys/sells: [buy_0, sell_0, ..., buy_9, sell_9]
      - Mutual exclusion per contract: at most one of buy_i, sell_i > 0
      - V' (length-10) where V'_i = buy_i - sell_i
      - Gross limit: sum_i |V'_i + P_i| <= gross_limit
      - Net limit: |sum_i (V'_i + P_i)| <= net_total_cap
      - Optional per-instrument cap: |V'_i + P_i| <= per_instrument_cap
      - Optional delta-regularization (D provided): hinge penalty on |(V'+P)·D|

    Returns (for compatibility with your current version):
      Vprime (length 10), final_positions (V'+P, length 10), objective_value
    """
    assert len(E) == 20, "E must be length 20 (buy/sell per 10 contracts)."
    assert len(P) == 10, "P must be length 10."
    if D is not None:
        assert len(D) == 10, "D must be length 10."

    N = 10
    M = max_qty_per_leg

    m = pulp.LpProblem("TradingEdgeOptimization", pulp.LpMaximize)

    # Decision vars
    buy  = [pulp.LpVariable(f"buy_{i}",  lowBound=0, upBound=M, cat=pulp.LpInteger) for i in range(N)]
    sell = [pulp.LpVariable(f"sell_{i}", lowBound=0, upBound=M, cat=pulp.LpInteger) for i in range(N)]
    y    = [pulp.LpVariable(f"dir_{i}",  lowBound=0, upBound=1, cat=pulp.LpBinary)  for i in range(N)]  # direction
    vprime = [pulp.LpVariable(f"vprime_{i}", lowBound=-M, upBound=M, cat=pulp.LpInteger) for i in range(N)]

    # Abs-value helpers for |V'_i + P_i| (gross/per-instrument caps)
    a = [pulp.LpVariable(f"abs_final_{i}", lowBound=0, cat=pulp.LpContinuous) for i in range(N)]

    # Base objective: sum(E * V)
    base_obj = pulp.lpSum(E[2*i] * buy[i] + E[2*i + 1] * sell[i] for i in range(N))

    # Mapping V' = buy - sell
    for i in range(N):
        m += vprime[i] == buy[i] - sell[i]

    # Mutual exclusion per contract
    for i in range(N):
        m += buy[i]  <= M * y[i]
        m += sell[i] <= M * (1 - y[i])

    # Linearize |V'_i + P_i| with a_i
    for i in range(N):
        final_i = vprime[i] + P[i]
        m += a[i] >=  final_i
        m += a[i] >= -final_i

    # Gross position limit
    m += pulp.lpSum(a) <= gross_limit

    # Optional per-instrument cap: |V'_i + P_i| <= per_instrument_cap
    if per_instrument_cap is not None:
        for i in range(N):
            m += a[i] <= per_instrument_cap

    # Net (portfolio-wide) position limit
    total_final = pulp.lpSum(vprime[i] + P[i] for i in range(N))
    m += total_final <=  net_total_cap
    m += total_final >= -net_total_cap

    # --- Delta regularization block (hinge on |(V'+P)·D|) ---
    if D is not None:
        # z = (V'+P)·D
        z_delta = pulp.LpVariable("delta_exposure", lowBound=None, upBound=None, cat=pulp.LpContinuous)
        m += z_delta == pulp.lpSum((vprime[i] + P[i]) * D[i] for i in range(N))

        # t = |z|
        t_abs = pulp.LpVariable("abs_delta", lowBound=0, cat=pulp.LpContinuous)
        m += t_abs >=  z_delta
        m += t_abs >= -z_delta

        # u = max(t - delta_tolerance, 0)
        u_hinge = pulp.LpVariable("delta_over_tolerance", lowBound=0, cat=pulp.LpContinuous)
        m += u_hinge >= t_abs - float(delta_tolerance)

        # # Optional hard cap: |(V'+P)·D| <= delta_tolerance
        # if hard_delta_cap:
        #     m += t_abs <= float(delta_tolerance)

        # Final objective = base - weight * u
        m += base_obj - float(delta_penalty_weight) * u_hinge
    else:
        m += base_obj

    # Solve
    m.solve(pulp.PULP_CBC_CMD(msg=False))

    # Extract solution (matching your current return style)
    Vprime = [int(pulp.value(vprime[i]) or 0) for i in range(N)]
    final_positions = [Vprime[i] + P[i] for i in range(N)]
    obj_value = float(pulp.value(m.objective))

    return Vprime, final_positions, obj_value


def solve_dumping(current_positions, option_tickers):
    P = [0] * 10
    Vprime = [0] * 10
    for i, ticker in enumerate(option_tickers):
        curr = current_positions.get(ticker, 0)
        P[i] = curr
        toTrade = -min(100, curr) if curr >= 0 else -max(-100, curr)
        Vprime[i] = toTrade
    return Vprime, [Vprime[i] + P[i] for i in range(10)]



def solve_hedging(current_etf_pos: int, new_option_pos: List[int], deltas: dict, option_tickers: List[str]) -> int:
    """
    Calculates the required trade in the underlying (RTM) to hedge the portfolio's delta.

    Args:
        current_etf_pos: The current position in the RTM ETF.
        new_option_pos: The predicted new positions for each option contract after the ILP trades.
        deltas: A dictionary mapping option tickers to their delta values.
        option_tickers: An ordered list of option tickers corresponding to new_option_pos.

    Returns:
        The integer number of RTM shares to trade (positive to buy, negative to sell).
    """
    # 1. Calculate the total delta from the new option positions.
    # The delta of the underlying (RTM) is 1.
    total_option_delta = 0
    for i, ticker in enumerate(option_tickers):
        total_option_delta += new_option_pos[i] * deltas.get(ticker, 0) * 100

    # 2. Determine the target RTM position to make the portfolio delta-neutral.
    # Target RTM position = - (Total Option Delta)
    target_etf_pos = -round(total_option_delta)
    # print(f'current delta {total_option_delta - target_etf_pos}')
    if abs(target_etf_pos) > 50000:
        if target_etf_pos < 0:
            target_etf_pos = -50000
        else:
            target_etf_pos = 50000

    # 3. Calculate the trade required to reach the target position.
    # Trade = Target Position - Current Position
    etf_trade_qty = target_etf_pos - current_etf_pos
    if abs(etf_trade_qty) > 10000:
        if etf_trade_qty < 0:
            etf_trade_qty = -10000
        else:
            etf_trade_qty = 10000
    
    if abs(total_option_delta + current_etf_pos + etf_trade_qty) > 2:
        print(f'====Unhedged: {total_option_delta + current_etf_pos + etf_trade_qty}')

    return etf_trade_qty




def _postOrder(session, ticker, size, type="MARKET"):
    if size == 0:
        return
    direction = "SELL" if size < 0 else "BUY"
    path = f'/v1/orders?ticker={ticker}&type={type}&quantity={abs(size)}&action={direction}'
    r = session.post(f"{BASE_URL}{path}")
    return

def NewTradeUpdate(session, optionTrades, optionTicker, ETFTrades):
    for i in range(10):
        _postOrder(session, optionTicker[i], optionTrades[i])
    _postOrder(session, "RTM", ETFTrades)
    return


def main(API_freq_seconds=0.1, max_ticks=300):
    T_prev = 0
    T = None
    VOL = None
    TRANSACT = 0.01

    cols = []
    tickers = ["RTM"] + [f"RTM{k}{cp}" for k in range(48, 53) for cp in ("C", "P")]
    for t in tickers:
        cols += [f"bid_{t}", f"ask_{t}"]
    ob = pd.DataFrame(columns=cols)

    with requests.Session() as session:
        session.headers.update(API_KEY)

        while True:
            ## get current tick, only act when I'm in a new tick
            T = get_tick(session)
            if T >= max_ticks:
                break
            if T == T_prev:
                time.sleep(API_freq_seconds)
                continue

            ## get the current vol
            new_vol = get_news(session)
            if new_vol != VOL:
                print(f"at time {T}, vol changed to {new_vol}")
            VOL = new_vol

            ## grab market data and process
            theos, delta, edge = ProcessMarket(session, tickers, ob, T, VOL, TRANSACT)

            ## grab position data
            positions = TraderUpdate(session)

            if 50<=T<=74 or 125<=T<=149 or 200<=T<=224 or 275<=T<=300:
                slowtime = 1
                if T < 75:
                    slowtime += T-50
                elif T < 150:
                    slowtime += T-125
                elif T < 225:
                    slowtime += T-200
                else:
                    slowtime += T-275
                MAX_PEN = 0.1
                MIN_PEN = 0
                VOL_PENALTY = (MIN_PEN + (MAX_PEN-MIN_PEN)*slowtime/25) * VOL *math.sqrt(1/52)

            # if True:
            #     slowtime = T+1
            #     d = 0 if T <75 else 75 if T < 150 else 150 if T < 225 else 225
            #     slowtime -= d
            #     MAX_PEN = 0.1
            #     MIN_PEN = 0
            #     VOL_PENALTY = (MIN_PEN + (MAX_PEN-MIN_PEN)*slowtime/75) * VOL *math.sqrt(1/52)

            else:
                VOL_PENALTY = 0

            '''
            ## dumping mode to get ready for new VOL (DEACTIVATED)
            option_tickers = [f"RTM{k}{cp}" for k in range(48, 53) for cp in ("C", "P")]
            posToTrade, newPos = solve_dumping(positions, option_tickers)
            print('dumping', T, posToTrade, newPos)
            '''
            
            ## set up and solve ILP
            option_tickers = [f"RTM{k}{cp}" for k in range(48, 53) for cp in ("C", "P")]
            E = []
            for ticker in option_tickers:
                buy_edge, sell_edge = edge.get(ticker, (0, 0))
                E.extend([buy_edge, sell_edge])
            P = [positions.get(ticker, 0) for ticker in option_tickers]

            # posToTrade, newPos, obj_value = solve_trading_ilp(E, P)

            posToTrade, newPos, obj_value = solve_trading_ilp_advanced(E, P, 
                                                                        D = [delta.get(ticker, 0) for ticker in option_tickers], 
                                                                        delta_penalty_weight=VOL_PENALTY)
            print(obj_value, T)
            
            # posToTrade, newPos, obj_value = solve_trading_ilp_advanced(E, P, 
            #                                                            D = [delta.get(ticker, 0) for ticker in option_tickers], 
            #                                                            hard_delta_cap=True, )
            ## based on predicted new positions, hedge accordingly
            etf_hedge_trade = solve_hedging(positions.get("RTM", 0), newPos, delta, option_tickers)

            ## make trades via API
            NewTradeUpdate(session, posToTrade, option_tickers, etf_hedge_trade)

            T_prev = T
            if T == 300:
                print('game end')


if __name__ == "__main__":
    main()

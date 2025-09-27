import time
import requests
import pandas as pd
import numpy as np
import re
import math
import pulp
from typing import List, Tuple, Dict, Any

BASE_URL = "http://localhost:9999"
API_KEY = {"X-API-Key": "Kevin"}

# --- Per-security hard limits from case config (price bands, decimals, max order size)
SECURITY_RULES: dict = {
    "CAD":  {"min": 0.99, "max": 1.01, "decimals": 4, "max_order": 2_500_000},
    "USD":  {"min": 0.70, "max": 1.30, "decimals": 4, "max_order": 2_500_000},
    "BULL": {"min": 6.00, "max": 15.00, "decimals": 2, "max_order": 10_000},
    "BEAR": {"min": 10.00, "max": 20.00, "decimals": 2, "max_order": 10_000},
    "RITC": {"min": 15.00, "max": 35.00, "decimals": 2, "max_order": 10_000},
}

# --- Lightweight state to avoid cancel/repost thrash and keep quotes persistent
LAST_REFRESH_TICK: int | None = None
REFRESH_EVERY_TICKS = 1      # only cancel/refresh quotes this often


def _get(session: requests.Session, path: str, timeout: float = 1):
    r = session.get(f"{BASE_URL}{path}", timeout=timeout)
    r.raise_for_status()
    return r.json()


# def _post_with_retry(session: requests.Session, path: str, max_retries: int = 3):
#     url = f"{BASE_URL}{path}"
#     for attempt in range(max_retries):
#         r = session.post(url)
#         if r.status_code == 429:
#             retry_after = r.headers.get("Retry-After")
#             try:
#                 wait_s = float(retry_after) if retry_after is not None else r.json().get("wait", 0.2)
#             except Exception:
#                 wait_s = 0.2
#             time.sleep(max(wait_s, 0.05))
#             continue
#         if r.status_code >= 400:
#             try:
#                 print("POST error:", r.status_code, r.text)
#             except Exception:
#                 pass
#             r.raise_for_status()
#         return r
#     return r

def _post_with_retry(session: requests.Session, path: str, max_retries: int = 3):
    """POST with respectful handling of 429 rate-limits.
    If server returns a price-band error ("price must be greater than X and less than Y"),
    auto-clamp the price param into (X, Y) and retry once.
    """
    base_url = f"{BASE_URL}{path}"
    attempted_clamp = False
    for attempt in range(max_retries):
        r = session.post(base_url)
        if r.status_code == 429:
            retry_after = r.headers.get("Retry-After")
            try:
                wait_s = float(retry_after) if retry_after is not None else r.json().get("wait", 0.2)
            except Exception:
                wait_s = 0.2
            time.sleep(max(wait_s, 0.05))
            continue

        if r.status_code >= 400:
            try:
                body = r.json()
                msg = str(body.get("message", ""))
            except Exception:
                msg = r.text
            m = re.search(r"price must be greater than\\s*([0-9]+(?:\\.[0-9]+)?)\\s*and\\s*less than\\s*([0-9]+(?:\\.[0-9]+)?)", msg, re.IGNORECASE)
            if m and not attempted_clamp:
                lo = float(m.group(1))
                hi = float(m.group(2))
                m2 = re.search(r"([?&])price=([0-9]+(?:\\.[0-9]+)?)", base_url)
                if m2:
                    cur_px = float(m2.group(2))
                    tick = 0.01
                    new_px = min(max(cur_px, lo + tick), hi - tick)
                    if abs(new_px - cur_px) >= 1e-9:
                        base_url = re.sub(r"([?&])price=([0-9]+(?:\\.[0-9]+)?)", lambda mo: f"{mo.group(1)}price={new_px:.2f}", base_url)
                        attempted_clamp = True
                        continue
            try:
                print("POST error:", r.status_code, r.text)
            except Exception:
                pass
            pass  # swallow 4xx/5xx quietly per user request
        return r
    return r


def get_tick(session):
    return int(_get(session, "/v1/case")["tick"])


def get_book(session, ticker):
    return _get(session, f"/v1/securities/book?ticker={ticker}")


def get_open_orders(session) -> list[dict]:
    return _get(session, "/v1/orders?status=OPEN")


def _remaining_qty(order: Dict[str, Any]) -> int:
    q = int(order.get("quantity", 0))
    qf = int(order.get("quantity_filled", 0))
    return max(q - qf, 0)


def MarketUpdate(session):
    def _anon_best_bid_ask(book):
        bids = book.get("bids", [])
        asks = book.get("asks", [])

        if bids:
            best_bid_entry = max(bids, key=lambda b: b["price"])
            best_bid = best_bid_entry["price"]
            bid_qty = max(0, best_bid_entry.get("quantity", 0) - best_bid_entry.get("quantity_filled", 0))
        else:
            best_bid, bid_qty = np.nan, np.nan

        if asks:
            best_ask_entry = min(asks, key=lambda a: a["price"])
            best_ask = best_ask_entry["price"]
            ask_qty = max(0, best_ask_entry.get("quantity", 0) - best_ask_entry.get("quantity_filled", 0))
        else:
            best_ask, ask_qty = np.nan, np.nan

        return (best_bid, bid_qty), (best_ask, ask_qty)

    tickers = ["RITC", "BULL", "BEAR", "USD"]
    out = {}
    for t in tickers:
        book = get_book(session, t)
        out[t] = _anon_best_bid_ask(book)
    return out


def TraderUpdate(session):
    securities = _get(session, "/v1/securities")
    positions = {}
    for sec in securities:
        positions[sec['ticker']] = sec['position']
    return positions


def _postOrder(session, ticker, size, type="MARKET"):
    if size == 0:
        return
    rules = SECURITY_RULES.get(ticker, {"max_order": 10**9})
    qty = int(min(abs(size), rules.get("max_order", 10**9)))
    direction = "SELL" if size < 0 else "BUY"
    path = f'/v1/orders?ticker={ticker}&type={type}&quantity={qty}&action={direction}'
    return _post_with_retry(session, path)


def _postLimit(session, ticker, size, price, type="LIMIT"):
    if size == 0:
        return
    rules = SECURITY_RULES.get(ticker, {"min": -1e12, "max": 1e12, "decimals": 2, "max_order": 10**9})
    qty = int(min(abs(size), rules.get("max_order", 10**9)))
    # Enforce strict band: (min, max) — server requires greater-than / less-than
    tick = 10 ** (-rules.get("decimals", 2))
    band_min = rules.get("min", -1e12) + tick
    band_max = rules.get("max", 1e12) - tick
    px = max(band_min, min(float(price), band_max))
    # Round to venue decimals
    px = round(px, rules.get("decimals", 2))
    px_str = f"{px:.{rules.get('decimals', 2)}f}"
    direction = "SELL" if size < 0 else "BUY"
    path = f'/v1/orders?ticker={ticker}&type={type}&quantity={qty}&action={direction}&price={px_str}'
    return _post_with_retry(session, path)


def _cancel_all(session):
    path = "/v1/commands/cancel?all=1"
    return _post_with_retry(session, path)


# -------------------- Taking arb (unchanged logic, uses sizes at best) --------------------

def TakingArb(session):
    """
    Take the obvious cross if it exceeds (conv fee + cushion).
    Use correct currencies and size by the tightest leg (cap child orders).
    """
    # --- Tunables
    CONV_FEE_PER_SHARE = 0.15   # creation/redemption fee per ETF share
    TAKE_CUSHION       = 0.06   # extra edge you require beyond fee
    CHILD_CAP          = 10_000 # per-order cap (typical sim rule)

    # Snapshot books
    book = MarketUpdate(session)
    (bull_bid, bull_bid_qty), (bull_ask, bull_ask_qty) = book['BULL']
    (bear_bid, bear_bid_qty), (bear_ask, bear_ask_qty) = book['BEAR']
    (ritc_bid_usd, ritc_bid_qty), (ritc_ask_usd, ritc_ask_qty) = book['RITC']
    (fx_bid, _), (fx_ask, _) = book["USD"]
    fx_mid = (fx_bid + fx_ask) / 2.0

    # Convert ETF quotes to CAD for apple-to-apple comparison
    ritc_bid_cad = ritc_bid_usd * fx_mid
    ritc_ask_cad = ritc_ask_usd * fx_mid

    # Threshold
    take_threshold = CONV_FEE_PER_SHARE + TAKE_CUSHION

    # --- Case 1: ETF rich vs basket -> SELL RITC, BUY BULL & BEAR
    edge_rich = ritc_bid_cad - (bull_ask + bear_ask)
    if edge_rich > take_threshold:
        take_size = min(int(ritc_bid_qty), int(bull_ask_qty), int(bear_ask_qty), CHILD_CAP)
        if take_size > 0:
            _postOrder(session, "BULL",  take_size, type="MARKET")
            _postOrder(session, "BEAR",  take_size, type="MARKET")
            _postOrder(session, "RITC", -take_size, type="MARKET")
        return

    # Refresh once before checking the second direction
    book = MarketUpdate(session)
    (bull_bid, bull_bid_qty), (bull_ask, bull_ask_qty) = book['BULL']
    (bear_bid, bear_bid_qty), (bear_ask, bear_ask_qty) = book['BEAR']
    (ritc_bid_usd, ritc_bid_qty), (ritc_ask_usd, ritc_ask_qty) = book['RITC']
    (fx_bid, _), (fx_ask, _) = book["USD"]
    fx_mid = (fx_bid + fx_ask) / 2.0

    ritc_bid_cad = ritc_bid_usd * fx_mid
    ritc_ask_cad = ritc_ask_usd * fx_mid

    # --- Case 2: ETF cheap vs basket -> BUY RITC, SELL BULL & BEAR
    edge_cheap = (bull_bid + bear_bid) - ritc_ask_cad
    if edge_cheap > take_threshold:
        take_size = min(int(ritc_ask_qty), int(bull_bid_qty), int(bear_bid_qty), CHILD_CAP)
        if take_size > 0:
            _postOrder(session, "BULL", -take_size, type="MARKET")
            _postOrder(session, "BEAR", -take_size, type="MARKET")
            _postOrder(session, "RITC",  take_size, type="MARKET")
    return


# -------------------- Making arb (persistent, passive quotes) --------------------

def MakingArb(session):
    """
    Cross-book market making with inventory skew & sticky quotes.
    - Compute everything in CAD; convert back to USD only when posting RITC orders.
    - Keep *one* resting limit per side per symbol; refresh only every REFRESH_EVERY_TICKS.
    - Respect API rate limits when posting/cancelling.
    """

    global LAST_REFRESH_TICK

    # ---------- Tunables ----------
    TICK_CAD            = 0.01      # price tick for BULL/BEAR (CAD)
    TICK_USD            = 0.01      # price tick for RITC (USD)
    BASE_EDGE_CAD       = -0.01      # base maker edge for stocks, CAD
    BASE_EDGE_RITC_CAD  = -0.01      # base maker edge for ETF, CAD-equivalent
    K_U_CAD             = 0.0001   # basket-exposure skew coeff (CAD per share of U_exp)
    K_D_CAD             = 0.0001   # dispersion-exposure skew coeff (CAD per share of D_exp)
    CHILD_SIZE          = 2500    # per-side child order size

    # ---------- Snapshot books, positions, and open orders ----------
    book = MarketUpdate(session)
    positions = TraderUpdate(session)
    open_orders = get_open_orders(session)  # current open orders (ours)

    (bull_bid, bull_bid_qty), (bull_ask, bull_ask_qty) = book['BULL']   # CAD
    (bear_bid, bear_bid_qty), (bear_ask, bear_ask_qty) = book['BEAR']   # CAD
    (ritc_bid_usd, ritc_bid_qty), (ritc_ask_usd, ritc_ask_qty) = book['RITC']  # USD
    (fx_bid, _), (fx_ask, _) = book["USD"]                              # USD/CAD

    # Convert useful mids to CAD for *all* calculations
    fx_mid            = (fx_bid + fx_ask) / 2.0
    bull_mid_cad      = 0.5 * (bull_bid + bull_ask)
    bear_mid_cad      = 0.5 * (bear_bid + bear_ask)
    ritc_mid_cad      = 0.5 * (ritc_bid_usd + ritc_ask_usd) * fx_mid

    # ---------- Single fair value in CAD ----------
    fv_ritc_cad = bull_mid_cad + bear_mid_cad

    # ---------- Inventory exposures (shares) ----------
    q_E = positions.get("RITC", 0)
    q_A = positions.get("BULL", 0)
    q_B = positions.get("BEAR", 0)

    u_exp = q_E + 0.5 * (q_A + q_B)     # basket exposure
    d_exp = 0.5 * (q_A - q_B)           # dispersion exposure

    # ---------- Compute edges (CAD) with U/D skew ----------
    edge_ritc_bid_cad = max(BASE_EDGE_RITC_CAD + K_U_CAD * (+u_exp), TICK_CAD)
    edge_ritc_ask_cad = max(BASE_EDGE_RITC_CAD - K_U_CAD * (+u_exp), TICK_CAD)

    edge_bull_bid_cad = max(BASE_EDGE_CAD + (0.5 * K_U_CAD * u_exp) + (+K_D_CAD * d_exp), TICK_CAD)
    edge_bull_ask_cad = max(BASE_EDGE_CAD - (0.5 * K_U_CAD * u_exp) - (+K_D_CAD * d_exp), TICK_CAD)

    edge_bear_bid_cad = max(BASE_EDGE_CAD + (0.5 * K_U_CAD * u_exp) + (-K_D_CAD * d_exp), TICK_CAD)
    edge_bear_ask_cad = max(BASE_EDGE_CAD - (0.5 * K_U_CAD * u_exp) - (-K_D_CAD * d_exp), TICK_CAD)

    # ---------- Define anchors ----------
    anchor_ritc_cad = fv_ritc_cad
    anchor_bull_cad = fv_ritc_cad - bear_mid_cad
    anchor_bear_cad = fv_ritc_cad - bull_mid_cad

    # ---------- Build target quotes (CAD) ----------
    ritc_bid_target_cad = anchor_ritc_cad - edge_ritc_bid_cad
    ritc_ask_target_cad = anchor_ritc_cad + edge_ritc_ask_cad

    bull_bid_target_cad = anchor_bull_cad - edge_bull_bid_cad
    bull_ask_target_cad = anchor_bull_cad + edge_bull_ask_cad

    bear_bid_target_cad = anchor_bear_cad - edge_bear_bid_cad
    bear_ask_target_cad = anchor_bear_cad + edge_bear_ask_cad

    # ---------- Ensure passivity vs current inside ----------
    bull_bid_px = min(bull_bid + TICK_CAD, bull_ask - TICK_CAD, bull_bid_target_cad)
    bull_ask_px = max(bull_ask - TICK_CAD, bull_bid + TICK_CAD, bull_ask_target_cad)

    bear_bid_px = min(bear_bid + TICK_CAD, bear_ask - TICK_CAD, bear_bid_target_cad)
    bear_ask_px = max(bear_ask - TICK_CAD, bear_bid + TICK_CAD, bear_ask_target_cad)

    ritc_bid_px_cad = min(ritc_mid_cad, ritc_bid_target_cad)
    ritc_ask_px_cad = max(ritc_mid_cad, ritc_ask_target_cad)

    # Convert ETF quote prices back to USD and round to USD tick
    ritc_bid_px_usd = round(max((ritc_bid_px_cad / fx_mid), 0.0) / TICK_USD) * TICK_USD
    ritc_ask_px_usd = round(max((ritc_ask_px_cad / fx_mid), 0.0) / TICK_USD) * TICK_USD

    # Ensure USD passivity vs current inside
    ritc_bid_px_usd = min(ritc_bid_px_usd, ritc_ask_usd - TICK_USD)
    ritc_ask_px_usd = max(ritc_ask_px_usd, ritc_bid_usd + TICK_USD)

    # ---------- Persistence policy ----------
    tick_now = get_tick(session)
    needs_refresh = (LAST_REFRESH_TICK is None) or ((tick_now - LAST_REFRESH_TICK) >= REFRESH_EVERY_TICKS)

    if needs_refresh:
        # Clean slate to enforce one-per-side quotes and keep them fresh
        _cancel_all(session)
        LAST_REFRESH_TICK = tick_now
        # Post fresh quotes immediately after cancel (fast to the book)
        if bull_ask_px - bull_bid_px >= TICK_CAD:
            _postLimit(session, "BULL", size=+CHILD_SIZE, price=round(bull_bid_px, 2))
            _postLimit(session, "BULL", size=-CHILD_SIZE, price=round(bull_ask_px, 2))

        if bear_ask_px - bear_bid_px >= TICK_CAD:
            _postLimit(session, "BEAR", size=+CHILD_SIZE, price=round(bear_bid_px, 2))
            _postLimit(session, "BEAR", size=-CHILD_SIZE, price=round(bear_ask_px, 2))

        if ritc_ask_px_usd - ritc_bid_px_usd >= TICK_USD:
            _postLimit(session, "RITC", size=+CHILD_SIZE, price=round(ritc_bid_px_usd, 2))
            _postLimit(session, "RITC", size=-CHILD_SIZE, price=round(ritc_ask_px_usd, 2))
        return

    # Between refreshes: if a side has *no* open order, backfill one quickly.
    def _has_open(ticker: str, action: str) -> bool:
        for o in open_orders:
            if o.get("ticker") == ticker and o.get("action") == action and _remaining_qty(o) > 0:
                return True
        return False

    if not _has_open("BULL", "BUY") and bull_ask_px - bull_bid_px >= TICK_CAD:
        _postLimit(session, "BULL", size=+CHILD_SIZE, price=round(bull_bid_px, 2))
    if not _has_open("BULL", "SELL") and bull_ask_px - bull_bid_px >= TICK_CAD:
        _postLimit(session, "BULL", size=-CHILD_SIZE, price=round(bull_ask_px, 2))

    if not _has_open("BEAR", "BUY") and bear_ask_px - bear_bid_px >= TICK_CAD:
        _postLimit(session, "BEAR", size=+CHILD_SIZE, price=round(bear_bid_px, 2))
    if not _has_open("BEAR", "SELL") and bear_ask_px - bear_bid_px >= TICK_CAD:
        _postLimit(session, "BEAR", size=-CHILD_SIZE, price=round(bear_ask_px, 2))

    if not _has_open("RITC", "BUY") and ritc_ask_px_usd - ritc_bid_px_usd >= TICK_USD:
        _postLimit(session, "RITC", size=+CHILD_SIZE, price=round(ritc_bid_px_usd, 2))
    if not _has_open("RITC", "SELL") and ritc_ask_px_usd - ritc_bid_px_usd >= TICK_USD:
        _postLimit(session, "RITC", size=-CHILD_SIZE, price=round(ritc_ask_px_usd, 2))

    return


# -------------------- FX utilities --------------------

def FXClose(session):
    positions = TraderUpdate(session)
    USDpos = positions['USD']
    if abs(USDpos) > 100:
        _postOrder(session, "USD", int(-USDpos), type="MARKET")


def FXCloseCAD(session):
    positions = TraderUpdate(session)
    CADpos = positions["CAD"]
    USDpos = positions['USD']
    book = MarketUpdate(session)
    price = (book["USD"][0][0] + book["USD"][1][0])/2
    if abs(CADpos) > 100:
        _postOrder(session, "USD", int(CADpos/price), type="MARKET")


# def _accept_tender(session, tender_id: int):
#     path = f"/v1/tenders/{tender_id}"
#     r = _post_with_retry(session, path)
#     return r


# def evaluate_tenders_and_act(session):
#     # --- Tender logic ---
#     EDGE_STRONG_USD   = 0.15
#     EDGE_MIN_USD      = 0.02
#     K_EXPO_USD        = 0.00001

#     book = MarketUpdate(session)
#     positions = TraderUpdate(session)

#     (bull_bid, bull_bid_qty), (bull_ask, bull_ask_qty) = book['BULL']
#     (bear_bid, bear_bid_qty), (bear_ask, bear_ask_qty) = book['BEAR']
#     (ritc_bid_usd, _), (ritc_ask_usd, _) = book['RITC']
#     (fx_bid, _), (fx_ask, _) = book['USD']
#     fx_mid = (fx_bid + fx_ask)/2.0

#     basket_cost_cad      = bull_ask + bear_ask
#     basket_cost_usd      = basket_cost_cad / fx_mid
#     create_break_even    = basket_cost_usd + 0.15

#     basket_proceeds_cad  = bull_bid + bear_bid
#     basket_proceeds_usd  = basket_proceeds_cad / fx_mid
#     redeem_break_even    = basket_proceeds_usd - 0.15

#     bench_sell = max(ritc_bid_usd, create_break_even)
#     bench_buy  = min(ritc_ask_usd, redeem_break_even)

#     q_E = positions.get("RITC", 0)
#     q_A = positions.get("BULL", 0)
#     q_B = positions.get("BEAR", 0)
#     u_exp = q_E + 0.5*(q_A + q_B)

#     tenders = _get(session, '/v1/tenders')
#     if not tenders:
#         return

#     for t in tenders:
#         tid   = t.get('tender_id')
#         P_t   = float(t['price'])
#         qty   = int(t['quantity'])
#         side  = t['action']

#         signed_qty = -qty if side == "SELL" else qty

#         if side == "BUY":
#             edge = P_t - bench_sell
#             helps_exposure = (u_exp > 0)
#         else:
#             edge = bench_buy - P_t
#             helps_exposure = (u_exp < 0)

#         if edge < 0:
#             continue

#         min_edge_for_expo = max(0.00, EDGE_MIN_USD - K_EXPO_USD * abs(u_exp))
#         ok = (edge >= EDGE_STRONG_USD) or (helps_exposure and edge >= min_edge_for_expo)
#         if not ok:
#             continue

#         # All-or-none: accept full quantity
#         r = _accept_tender(session, tid)
#         if r is not None and getattr(r, "status_code", 200) < 400:
#             print(f"ACCEPTED tender id={tid} side={side} qty={qty} @ {P_t:.2f} USD  (edge={edge:.4f} USD/sh)")
#         else:
#             # Quiet failure (no exceptions)
#             try:
#                 print(f"Failed to accept tender {tid}: {getattr(r,'status_code','NA')} {getattr(r,'text','')}")
#             except Exception:
#                 pass


def main(API_freq_seconds=0.02, max_ticks=300):
    with requests.Session() as session:
        session.headers.update(API_KEY)

        while True:
            T = get_tick(session)

            # Tender handling
            # evaluate_tenders_and_act(session)

            # Persistent, sticky quotes
            MakingArb(session)

            # Opportunistic crossing
            TakingArb(session)

            # FX housekeeping
            FXClose(session)

            time.sleep(API_freq_seconds)

            print(f"Tick {T} done")


if __name__ == "__main__":
    main()

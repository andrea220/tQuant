"""Build a snapshot: the tables of ``MarketEnvironment.from_folder`` (``eq_spot.csv``, ``eq_dividends.csv``,
``fx_spot.csv``, ``correlations.csv``) plus ``ir_fixings.csv`` and ``snapshot_info.json``, from a source and the
universe. Curves and vols come later from the internal service (``internal.py``)."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from .history import (correlations, equity_fixings, historical_fx_vols, rolling_correlations,
                      update_history)
from .options import equity_option_quotes
from .universe import Curve, Instrument


DECLARED_WINDOW = 30          # days: a projection this close to a declared dividend is that dividend
SPECIAL_WINDOW = 3            # days: a projection this close to a declared special dividend is that special one
                              # (dropped with it; tighter: a regular dividend may be projected near a special one)
HISTORY_DAYS = 400            # days: dividends paid in this window kept (eq_dividends_history.csv), for the
                              # stocks whose projections do not reach a year (last year's dividends repeated)
# not regular cash dividends: stock events, and special (extraordinary) cash dividends, for which the exchanges adjust
# the listed options (strike, multiplier) and OTC terms usually do the same: they do not lower the forward
NON_CASH = ("split", "stock", "spinoff", "spin-off", "rights", "special")


def _to_date(value) -> date:
    return pd.Timestamp(value).date()


def index_dividends(source, bbg: str, field: str, today: date, years: float) -> list[tuple[date, float]]:
    """Projected dividends of an equity index in index points, week by week (``PERIODICITY_OVERRIDE = W`` from today
    to *years* ahead; Bloomberg projects about three years): ``[(week date, points)]``, positive weeks only. Each week
    is a discrete dividend with its date as ex-date."""
    end = today + timedelta(days=int(round(years * 365.25)))
    frame = source.bulk(bbg, field, {"PERIODICITY_OVERRIDE": "W", "START_DATE_OVERRIDE": today.strftime("%Y%m%d"),
                                     "END_DATE_OVERRIDE": end.strftime("%Y%m%d")})
    if frame.empty:
        return []
    date_col = frame.columns[0]
    points_col = next((c for c in frame.columns if "point" in c.lower() or "dividend" in c.lower()), frame.columns[-1])
    out = []
    for r in frame.to_dict("records"):
        d, points = r[date_col], r[points_col]
        if d in ("", None) or points is None or pd.isna(points):
            continue
        d = _to_date(d)
        if d > today and float(points) > 0:
            out.append((d, float(points)))
    return out


FUTURES_FIELDS = ["LAST_TRADEABLE_DT", "PX_BID", "PX_ASK", "PX_SETTLE", "OPEN_INT", "FUT_CONT_SIZE"]
FUTURES_COLUMNS = ["ticker", "ccy", "contract", "period_start", "period_end", "bid", "ask", "settle", "open_interest",
                   "multiplier", "realized"]


def _third_friday(year: int, month: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(4 - first.weekday()) % 7 + 14)


def _number(value):
    return None if value in ("", None) or pd.isna(value) else float(value)


def dividend_futures(source, code: str, ccy: str, chain: str, realized: str, today: date) -> list[dict]:
    """The annual (December) dividend futures of an equity index: the chain of *chain* (``FUT_CHAIN``), the contracts
    expiring in December after *today*, each on the dividends with ex-date after the previous December expiry (third
    Friday) up to its own; bid, ask, settlement, open interest, multiplier, and for the current period the dividends
    already paid (*realized*, the index of the period's paid dividends in points). Quarterly contracts dropped."""
    members = source.bulk(chain, "FUT_CHAIN")
    if members.empty:
        return []
    tickers = [str(t).strip() for t in members.iloc[:, 0] if str(t).strip()]
    ref = source.reference(tickers, FUTURES_FIELDS)
    paid = None
    if realized:
        paid = _number(source.reference([realized], ["PX_LAST"]).loc[realized, "PX_LAST"])
    rows = []
    for t in tickers:
        expiry = ref.loc[t, "LAST_TRADEABLE_DT"]
        if expiry in ("", None) or pd.isna(expiry):
            continue
        expiry = _to_date(expiry)
        if expiry.month != 12 or expiry <= today:
            continue
        start = _third_friday(expiry.year - 1, 12)
        rows.append({"ticker": code, "ccy": ccy, "contract": t, "period_start": start.isoformat(),
                     "period_end": expiry.isoformat(), "bid": _number(ref.loc[t, "PX_BID"]),
                     "ask": _number(ref.loc[t, "PX_ASK"]), "settle": _number(ref.loc[t, "PX_SETTLE"]),
                     "open_interest": _number(ref.loc[t, "OPEN_INT"]),
                     "multiplier": _number(ref.loc[t, "FUT_CONT_SIZE"]),
                     "realized": paid if start < today <= expiry else None})
    return sorted(rows, key=lambda r: r["period_end"])


def _months(tenor: str) -> int:
    n, unit = int(tenor[:-1]), tenor[-1].upper()
    return {"W": 0, "M": n, "Y": 12 * n}[unit] if unit != "W" else 0


def curve_quotes(source, curves: list[Curve], field: str) -> pd.DataFrame:
    """Quotes of the curve members (mid, decimal), one row per instrument: ``ccy, curve, tenor, instrument, quote,
    bloomberg, last_update``. Instruments: the index fixing (``fixing``, a deposit on its tenor: overnight on OIS
    curves, the Ibor tenor on Ibor curves), then OIS curves ``ois``, Ibor curves the FRAs up to 18M (``fra``, ending at
    the tenor, starting one index tenor earlier) and ``swap``."""
    rows = []
    for c in curves:
        members = source.bulk(c.bbg, field)
        if members.empty:
            raise ValueError(f"curve {c.ccy} {c.name}: no members from {c.bbg}")
        for _, m in members.iterrows():
            tenor, ticker = str(m["Tenor"]).strip(), str(m["Tenor Ticker"]).strip()
            if ticker.endswith("Index"):                  # the index fixing (overnight or Ibor): a deposit
                instrument = "fixing"
            elif c.kind == "ois":
                instrument = "ois"
            elif tenor[-1].upper() == "M" and _months(tenor) <= 18 or tenor.upper() == "18M":
                instrument = "fra"
            else:
                instrument = "swap"
            rows.append({"ccy": c.ccy, "curve": c.name, "tenor": tenor, "instrument": instrument,
                         "quote": round(float(m["Mid Yield"]) / 100.0, 10), "bloomberg": ticker,
                         "last_update": str(m.get("Last Update", ""))})
    return pd.DataFrame(rows, columns=["ccy", "curve", "tenor", "instrument", "quote", "bloomberg", "last_update"])


def build_tables(source, universe: list[Instrument], fields: dict, today: date, history: pd.DataFrame,
                 correlation, curves: list[Curve] = (), options: dict = None,
                 cache_dir: Path = None, fx_vol: dict = None, futures: dict = None) -> dict[str, pd.DataFrame]:
    """Snapshot tables of *universe* on *today* (``{file name: frame}``); with *options* (the ``options`` block of
    the settings) also ``eq_option_quotes.csv`` (chains cached in *cache_dir*). *correlation*: the ``correlation``
    block of the settings (``frequency``, ``window``, ``percentile``: :func:`rolling_correlations`), or a number of
    daily returns (the last ones, :func:`correlations`)."""
    tickers = [i.bbg for i in universe]
    print("step: spots and dividends", flush=True)
    ref = source.reference(tickers, [fields["price"], fields["currency"], fields["name"], fields["last_update"]])
    tables: dict[str, pd.DataFrame] = {}

    equities = [i for i in universe if i.kind == "equity"]
    currency = {i.bbg: str(ref.loc[i.bbg, fields["currency"]]) for i in universe}
    tables["eq_spot.csv"] = pd.DataFrame(
        [{"ticker": i.code, "ccy": currency[i.bbg], "spot": float(ref.loc[i.bbg, fields["price"]]), "repo": None,
          "div_yield": None} for i in equities], columns=["ticker", "ccy", "spot", "repo", "div_yield"])

    rows, paid = [], []
    for i in equities:
        if i.bbg.endswith(" Index"):                     # equity index: weekly projected dividends in points
            if fields.get("index_dividends"):
                rows += [{"ticker": i.code, "ccy": currency[i.bbg], "ex_date": d.isoformat(),
                          "pay_date": d.isoformat(), "amount": points}
                         for d, points in index_dividends(source, i.bbg, fields["index_dividends"], today,
                                                          fields.get("index_dividend_years", 6.2))]
            continue
        # declared dividends with a future ex-date (pay date known), then the projections (pay date = ex-date)
        # that are not within DECLARED_WINDOW days of a declared one (the same dividend, now announced) nor within
        # SPECIAL_WINDOW days of a declared special one (Bloomberg projects an announced special dividend too: the
        # listed options are adjusted for it, it is dropped like the declared one)
        declared, specials = [], []
        if fields.get("declared_dividends"):
            for r in source.bulk(i.bbg, fields["declared_dividends"]).to_dict("records"):
                ex, amount, kind = r.get("Ex-Date"), r.get("Dividend Amount"), str(r.get("Dividend Type") or "")
                if ex in ("", None) or pd.isna(ex) or amount is None or pd.isna(amount):
                    continue
                if any(w in kind.lower() for w in NON_CASH):
                    if "special" in kind.lower():
                        specials.append(_to_date(ex))
                    continue
                ex = _to_date(ex)
                pay = r.get("Payable Date")
                pay = _to_date(pay) if pay not in ("", None) and not pd.isna(pay) else ex
                row = {"ticker": i.code, "ccy": currency[i.bbg], "ex_date": ex.isoformat(),
                       "pay_date": pay.isoformat(), "amount": float(amount)}
                if ex > today and float(amount) > 0:
                    declared.append(ex)
                    rows.append(row)
                elif today - timedelta(days=HISTORY_DAYS) < ex <= today and float(amount) > 0:
                    paid.append(row)
        div = source.bulk(i.bbg, fields["dividends"])
        if div.empty:
            continue
        ex_col = next(c for c in div.columns if c.lower().startswith("ex"))
        amount_col = next(c for c in div.columns if "amount" in c.lower())
        type_col = next((c for c in div.columns if "type" in c.lower()), None)
        for _, r in div.iterrows():
            if pd.isna(r[ex_col]) or r[ex_col] in ("", None) or pd.isna(r[amount_col]):
                continue
            kind = "" if type_col is None or pd.isna(r[type_col]) else str(r[type_col]).lower()
            if any(w in kind for w in NON_CASH):
                continue                                 # a projection typed special / stock: options adjusted
            ex = _to_date(r[ex_col])
            if any(abs((ex - d).days) <= DECLARED_WINDOW for d in declared) \
                    or any(abs((ex - d).days) <= SPECIAL_WINDOW for d in specials):
                continue
            if ex > today and float(r[amount_col]) > 0:
                rows.append({"ticker": i.code, "ccy": currency[i.bbg], "ex_date": ex.isoformat(),
                             "pay_date": ex.isoformat(), "amount": float(r[amount_col])})
    rows.sort(key=lambda r: (r["ticker"], r["ex_date"]))
    tables["eq_dividends.csv"] = pd.DataFrame(rows, columns=["ticker", "ccy", "ex_date", "pay_date", "amount"])
    paid.sort(key=lambda r: (r["ticker"], r["ex_date"]))
    tables["eq_dividends_history.csv"] = pd.DataFrame(paid, columns=["ticker", "ccy", "ex_date", "pay_date", "amount"])
    if futures:                                          # equity indices: listed annual dividend futures
        print("step: dividend futures", flush=True)
        fut_rows = []
        for i in equities:
            spec = futures.get(i.bbg)
            if spec:
                fut_rows += dividend_futures(source, i.code, currency[i.bbg], spec["chain"], spec.get("realized"), today)
        tables["eq_dividend_futures.csv"] = pd.DataFrame(fut_rows, columns=FUTURES_COLUMNS)

    tables["fx_spot.csv"] = pd.DataFrame(
        [{"base": i.fx_base, "quote": i.fx_quote, "spot": float(ref.loc[i.bbg, fields["price"]])}
         for i in universe if i.kind == "fx"], columns=["base", "quote", "spot"])

    tables["ir_fixings.csv"] = pd.DataFrame(
        [{"index": i.code, "ccy": currency[i.bbg], "fixing_date": _to_date(ref.loc[i.bbg, fields["last_update"]]).isoformat(),
          "value": round(float(ref.loc[i.bbg, fields["price"]]) / 100.0, 10), "bloomberg": i.bbg}
         for i in universe if i.kind == "fixing"], columns=["index", "ccy", "fixing_date", "value", "bloomberg"])

    if curves:
        print("step: curve quotes", flush=True)
        tables["ir_quotes.csv"] = curve_quotes(source, list(curves), fields["curve_rates"])

    if options and equities:
        rates = {ccy: float(ref.loc[bbg, fields["price"]]) / 100.0 for ccy, bbg in (options.get("rates") or {}).items()
                 if bbg in ref.index}                    # overnight fixings: forward estimates for the strikes
        spots = {i.bbg: float(ref.loc[i.bbg, fields["price"]]) for i in equities}
        tables["eq_option_quotes.csv"] = equity_option_quotes(source, equities, spots, currency,
                                                              tables["eq_dividends.csv"], rates, options,
                                                              Path(cache_dir), today, history)

    print("step: correlations and FX vols", flush=True)
    tables.update(cross_tables(history, [(i, currency[i.bbg]) for i in equities],
                               [(i, float(ref.loc[i.bbg, fields["price"]])) for i in universe if i.kind == "fx"],
                               today, correlation, fx_vol))
    return tables


def cross_tables(history: pd.DataFrame, equities: list, fx: list, today: date, correlation,
                 fx_vol: dict = None) -> dict[str, pd.DataFrame]:
    """The tables computed from the price history of every instrument together: ``correlations.csv``,
    ``eq_fixings.csv``, ``fx_vol.csv``.

    Args:
        history: Long price history (Bloomberg tickers).
        equities: ``[(Instrument, ccy)]`` of the equities.
        fx: ``[(Instrument, spot)]`` of the FX pairs.
        today: Snapshot date.
        correlation: The ``correlation`` block of the settings, or a number of daily returns.
        fx_vol: The ``fx_vol`` block of the settings.
    """
    names = {i.bbg: f"EQ:{ccy}:{i.code}" for i, ccy in equities}
    names.update({i.bbg: f"FX:{i.fx_quote}:{i.code}" for i, _ in fx})
    out = {}
    if isinstance(correlation, dict):
        out["correlations.csv"] = rolling_correlations(
            history, names, correlation.get("frequency", "W-FRI"), int(correlation.get("window", 13)),
            float(correlation.get("percentile", 90.0)), float(correlation.get("fx_percentile", 50.0)))
    else:
        out["correlations.csv"] = correlations(history, names, int(correlation))
    out["eq_fixings.csv"] = equity_fixings(history, {i.bbg: (i.code, ccy) for i, ccy in equities}, today)
    fx_vol = fx_vol or {}                                   # historical FX vols: the quanto drift
    out["fx_vol.csv"] = historical_fx_vols(history, {i.bbg: (i.fx_base, i.fx_quote, spot) for i, spot in fx}, today,
                                           fx_vol.get("frequency", "W-FRI"), int(fx_vol.get("periods", 52)))
    return out


def write_snapshot(root: Path, tables: dict[str, pd.DataFrame], info: dict, now: datetime) -> Path:
    """Write the tables under ``root/<yyyymmdd>/<hhmm>/`` with ``snapshot_info.json``; returns the folder."""
    folder = Path(root) / now.strftime("%Y%m%d") / now.strftime("%H%M")
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(folder / name, index=False)
    (folder / "snapshot_info.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    return folder


def run(source, universe: list[Instrument], settings: dict, base: Path, now: datetime,
        curves: list[Curve] = (), selected: list = None) -> Path:
    """Update the history, build the tables and write the snapshot (the whole manual run). *selected*: the names asked
    for in a selected download (recorded in ``snapshot_info.json``)."""
    fields, out = settings["fields"], settings["output"]
    priced = [i.bbg for i in universe if i.kind in ("equity", "fx")]
    print("step: price history", flush=True)
    history = update_history(Path(base) / out["history"] / "prices.parquet", source, priced, fields["price"],
                             settings["history"]["years"], now.date())
    tables = build_tables(source, universe, fields, now.date(), history, settings["correlation"],
                          curves, settings.get("options"), Path(base) / out.get("cache", "cache") / "option_chains",
                          fx_vol=settings.get("fx_vol"), futures=settings.get("dividend_futures"))
    info = {"created": now.isoformat(timespec="seconds"), "source": type(source).__name__,
            "universe": [i.bbg for i in universe], "fields": fields,
            "history": {"rows": int(len(history)), "first": str(history["date"].min().date()) if len(history) else None},
            "rows": {name: int(len(frame)) for name, frame in tables.items()},
            "curves": {c.label: c.bbg for c in curves},
            "selected": list(selected) if selected else None,
            "correlation": dict(tables["correlations.csv"].attrs),
            "fx_vol": dict(tables["fx_vol.csv"].attrs),
            "missing": "ir_vol: from the internal service (not yet); fx_vol: historical, flat (implied FX vols not yet); curves: quotes only (ir_quotes.csv), "
                       "bootstrapped by tQuant; eq_vol / eq_repo: from the option quotes (eq_option_quotes.csv), "
                       "built by tQuant"}
    print("step: writing the snapshot", flush=True)
    return write_snapshot(Path(base) / out["snapshots"], tables, info, now)

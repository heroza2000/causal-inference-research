"""The equity universe this research covers.

A plain list of symbols, defined here and nowhere else. This module imports
nothing from the project and nothing imports into it, so the universe can be
reused anywhere without creating a dependency between codebases.

``SPY`` is an index ETF rather than a single name. It is kept because an index
is a useful control series, but it is tagged in :data:`NON_SINGLE_NAME` so an
analysis can drop it rather than silently treating it as a company.
"""

from __future__ import annotations

__all__ = ["UNIVERSE", "NON_SINGLE_NAME", "single_names", "SECTORS"]

UNIVERSE: tuple[str, ...] = (
    # Mega-cap technology
    "AVGO", "NVDA", "GOOGL", "META", "MSFT", "AMZN", "AAPL", "TSLA",
    # Financials
    "COF", "BAC", "JPM", "GS", "WFC", "BLK", "AXP", "V", "TRV",
    # Semiconductors and semiconductor capital equipment
    "MU", "AMD", "LRCX", "ASML", "AMAT", "CDNS", "SNPS", "KLAC", "ADI",
    "MRVL", "TSM", "INTC", "ENTG", "ACLS", "AEIS", "AZTA", "MKSI", "CAMT",
    "ONTO", "CGNX", "SNDK", "WDC", "STX", "SIMO", "LITE", "COHR", "GLW",
    # Software and security
    "PANW", "CRWD", "CRM", "NOW", "ORCL", "DELL", "CSCO", "IBM", "APP",
    "SPOT",
    # Healthcare and pharmaceuticals
    "LLY", "JNJ", "BMY", "ABT", "DHR", "AMGN", "MRK", "UNH",
    # Industrials
    "BA", "HON", "DOV", "ETN", "GE", "CAT", "MMM", "DHI",
    # Consumer and staples
    "PG", "HD", "COST", "NKE", "TJX", "WMT", "KO", "MCD", "TXRH", "DIS",
    # Energy, materials, utilities, telecom
    "CVX", "LIN", "DOW", "VZ",
    # Index
    "SPY",
    # Unresolved: a single-letter symbol with no clear current issuer. Kept
    # so the universe matches the existing list exactly, but expect the data
    # fetch to fail on it and handle that rather than dropping the row.
    "Q",
)

#: Symbols that are not individual companies and may need excluding.
NON_SINGLE_NAME: frozenset[str] = frozenset({"SPY"})

#: Symbols known to be unreliable or unresolved at the data source.
UNRESOLVED: frozenset[str] = frozenset({"Q"})

#: Coarse sector grouping, for stratified sampling and subgroup analysis.
SECTORS: dict[str, tuple[str, ...]] = {
    "mega_tech": ("AVGO", "NVDA", "GOOGL", "META", "MSFT", "AMZN", "AAPL", "TSLA"),
    "financials": ("COF", "BAC", "JPM", "GS", "WFC", "BLK", "AXP", "V", "TRV"),
    "semis": (
        "MU", "AMD", "LRCX", "ASML", "AMAT", "CDNS", "SNPS", "KLAC", "ADI",
        "MRVL", "TSM", "INTC", "ENTG", "ACLS", "AEIS", "AZTA", "MKSI",
        "CAMT", "ONTO", "CGNX", "SNDK", "WDC", "STX", "SIMO", "LITE",
        "COHR", "GLW",
    ),
    "software": (
        "PANW", "CRWD", "CRM", "NOW", "ORCL", "DELL", "CSCO", "IBM", "APP",
        "SPOT",
    ),
    "healthcare": ("LLY", "JNJ", "BMY", "ABT", "DHR", "AMGN", "MRK", "UNH"),
    "industrials": ("BA", "HON", "DOV", "ETN", "GE", "CAT", "MMM", "DHI"),
    "consumer": (
        "PG", "HD", "COST", "NKE", "TJX", "WMT", "KO", "MCD", "TXRH", "DIS",
    ),
    "other": ("CVX", "LIN", "DOW", "VZ"),
    "index": ("SPY",),
    "unresolved": ("Q",),
}


def single_names(include_unresolved: bool = False) -> tuple[str, ...]:
    """The universe with index products removed.

    Parameters
    ----------
    include_unresolved
        Keep symbols listed in :data:`UNRESOLVED`. Defaults to dropping them,
        because a symbol whose data fetch fails produces an empty series, and
        an empty series silently becomes a missing row rather than an error.
    """
    excluded = set(NON_SINGLE_NAME)
    if not include_unresolved:
        excluded |= set(UNRESOLVED)
    return tuple(s for s in UNIVERSE if s not in excluded)

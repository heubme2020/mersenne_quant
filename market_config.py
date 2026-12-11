"""Trading venues and candidate file suffixes used by the selection pipeline."""

MARKET_EXCHANGES = {
    'US': ('AMEX', 'NASDAQ', 'NYSE'),
    'CN': ('SHZ', 'SHH'),
    'EU': ('PAR', 'XETRA', 'FSX', 'LSE', 'STO', 'WSE', 'SIX', 'OSL'),
}
MARKET_SUFFIX = {'US': '_us', 'CN': '', 'EU': '_eu'}
MARKET_LABELS = {'US': 'America', 'CN': 'China', 'EU': 'Europe'}
# Minimum median daily turnover in USD, CNY and EUR, respectively.
MIN_MEDIAN_TURNOVER = {'US': 50_000, 'CN': 350_000, 'EU': 50_000}

CN_REPORT_DEADLINES = {331: 430, 630: 831, 930: 1031, 1231: 430}


def cn_report_deadline(periods):
    """Conservative availability proxy for local A-share data without filing dates."""
    month_day = periods % 10000
    year = periods // 10000 + month_day.eq(1231)
    return year * 10000 + month_day.map(CN_REPORT_DEADLINES)

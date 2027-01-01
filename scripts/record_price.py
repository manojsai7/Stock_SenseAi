"""Run after close, sequentially. Existing forecasts and outcomes are never replaced."""
import logging
from backend.services import price_service as prices
from backend.services import price_records as records
from backend.services import selected


def main():
    failed = []
    for symbol in prices.locks:
        try:
            missing = records.record(symbol,selected.estimate)
            if missing:
                logging.error("%s needs data review for %s",symbol, missing)
                failed.append(symbol)
            print(symbol, selected.history(symbol)["summary"], flush=True)
        except Exception:
            logging.exception("Failed to record %s",symbol)
            failed.append(symbol)
    if failed:
        raise SystemExit("Incomplete record run: "+", ".join(failed))


if __name__=="__main__":
    main()

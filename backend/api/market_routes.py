from typing import Literal
from fastapi import APIRouter
from backend.services import market_feed, selected

router=APIRouter(tags=['Market and validation'])


@router.get('/market/overview')
def overview():
    return market_feed.overview()


@router.get('/market/{symbol}/candles')
def candles(symbol:str,period:Literal['1D','1W','1M','3M','6M','1Y','5Y']='1D'):
    return market_feed.candles(symbol.upper(),period)


@router.get('/forecast/{symbol}')
def forecast(symbol:str):
    return selected.current(symbol.upper())


@router.get('/forecast/{symbol}/history')
def history(symbol:str,scope:Literal['recorded','simulation']='recorded',inputs:bool=False):
    if scope=='recorded':
        return selected.history(symbol.upper(),inputs)
    return dict(scope=scope,**selected.research(symbol.upper()))


@router.get('/forecast/{symbol}/performance')
def performance(symbol:str):
    book=selected.history(symbol.upper())
    return dict(symbol=symbol.upper(),recorded=book['summary'],simulation=selected.research(symbol.upper())['metrics'])


@router.get('/research/{symbol}')
def study(symbol:str):
    return selected.research(symbol.upper())

import React from 'react';
import { Clock, TrendingDown, TrendingUp } from 'lucide-react';
import HelpTooltip from './common/HelpTooltip';
import CountUp from './reactbits/CountUp';
import SpotlightCard from './reactbits/SpotlightCard';

const price = (value) => value === null || value === undefined || !Number.isFinite(Number(value))
  ? '—'
  : `₹${Number(value).toLocaleString('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

const volume = (value) => value === null || value === undefined || !Number.isFinite(Number(value))
  ? '—'
  : Number(value).toLocaleString('en-IN');

function DataStatus({ status, source }) {
  const normalized = String(status || 'UNKNOWN').toUpperCase();
  const label = normalized === 'LIVE' ? 'Live feed'
    : normalized === 'STALE' ? 'Cached data'
      : normalized === 'FALLBACK' || normalized === 'OFFLINE' ? 'Fallback data'
        : normalized === 'UNKNOWN' ? 'Quote status unknown' : normalized.replaceAll('_', ' ');
  const className = normalized === 'LIVE' ? 'status-live'
    : normalized === 'STALE' ? 'status-stale'
      : normalized === 'FALLBACK' || normalized === 'OFFLINE' ? 'status-fallback' : 'status-unknown';
  return <span className={`data-status ${className}`}><i />{label}{source ? ` · ${source}` : ''}</span>;
}

export default function StockHeader({ info, quote, latestCandle, prevCandle, symbol: propSymbol, loading = false }) {
  if (loading && !info && !quote && !latestCandle) {
    return <section className="stock-overview fintech-card" aria-label="Loading selected equity" aria-busy="true">
      <div className="hero-copy"><span className="section-index">SELECTED EQUITY</span><div className="skeleton-shimmer hero-skeleton-title" /><div className="skeleton-shimmer hero-skeleton-price" /></div>
      <div className="hero-stats">{[1, 2, 3, 4].map((key) => <div className="skeleton-shimmer hero-skeleton-stat" key={key} />)}</div>
    </section>;
  }

  const symbol = quote?.symbol || info?.symbol || propSymbol || 'NSE EQUITY';
  const displaySymbol = quote?.display_symbol || symbol.replace(/\.NS$/i, '');
  const name = info?.name || displaySymbol;

  const hasLivePrice = quote?.price !== null && quote?.price !== undefined;
  const effectivePrice = hasLivePrice ? quote.price : (info?.current_price ?? latestCandle?.close ?? null);
  const effectivePrevClose = quote?.previous_close ?? info?.previous_close ?? prevCandle?.close ?? null;
  const computedChange = quote?.change !== null && quote?.change !== undefined && hasLivePrice
    ? Number(quote.change)
    : (effectivePrice !== null && effectivePrevClose !== null ? Number(effectivePrice) - Number(effectivePrevClose) : null);
  const computedChangePct = quote?.change_pct !== null && quote?.change_pct !== undefined && hasLivePrice
    ? Number(quote.change_pct)
    : (computedChange !== null && effectivePrevClose ? (computedChange / Number(effectivePrevClose)) * 100 : null);

  const isPositive = Number(computedChange) >= 0;
  const changeAvailable = computedChange !== null && computedChange !== undefined && Number.isFinite(Number(computedChange));
  const updated = quote?.last_updated || quote?.timestamp;
  const timeLabel = updated ? new Date(updated).toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit', timeZone: 'Asia/Kolkata' }) : null;

  const dayLow = quote?.day_low ?? latestCandle?.low ?? null;
  const dayHigh = quote?.day_high ?? latestCandle?.high ?? null;
  const dayRange = dayLow !== null && dayLow !== undefined && dayHigh !== null && dayHigh !== undefined
    ? `${price(dayLow)} — ${price(dayHigh)}` : '—';
  const effectiveVolume = (quote?.volume && quote.volume > 0) ? quote.volume : (latestCandle?.volume ?? null);
  const range52 = info?.fifty_two_week_low && info?.fifty_two_week_high
    ? `${price(info.fifty_two_week_low)} — ${price(info.fifty_two_week_high)}` : '—';

  const effectiveStatus = hasLivePrice
    ? quote?.data_status
    : (latestCandle?.close ? 'FALLBACK' : quote?.data_status);
  const effectiveSource = hasLivePrice
    ? quote?.source
    : (latestCandle?.date ? `Last completed close (${latestCandle.date})` : quote?.source);

  return (
    <section className="stock-overview fintech-card" aria-labelledby="stock-title">
      <div className="hero-copy">
        <span className="section-index stock-eyebrow">SELECTED EQUITY <i /> NSE / CASH</span>
        <div className="stock-title-row">
          <h1 id="stock-title">{displaySymbol}</h1>
          <span className="stock-sector">{info?.sector || 'Listed equity'}</span>
        </div>
        <p className="stock-company">{name}</p>
        <div className="hero-price-row">
          <strong className="hero-price tabular-num">
            {effectivePrice !== null ? <CountUp value={effectivePrice} prefix="₹" decimals={2} duration={460} /> : '—'}
          </strong>
          {changeAvailable && <span className={`hero-change ${isPositive ? 'is-positive' : 'is-negative'}`}>
            {isPositive ? <TrendingUp size={15} /> : <TrendingDown size={15} />}
            {isPositive ? '+' : ''}{Number(computedChange).toFixed(2)} ({isPositive ? '+' : ''}{Number(computedChangePct || 0).toFixed(2)}%)
          </span>}
        </div>
        <div className="hero-source-line">
          <DataStatus status={effectiveStatus} source={effectiveSource} />
          {hasLivePrice && timeLabel && <span className="quote-time"><Clock size={13} /> Updated {timeLabel} IST</span>}
          {!hasLivePrice && !latestCandle && <span className="quote-time">Live quote unavailable · waiting for backend feed</span>}
        </div>
      </div>

      <dl className="hero-stats">
        <SpotlightCard as="div" className="hero-stat hero-stat-range">
          <dt>
            DAY RANGE
            <HelpTooltip title="Day's Price Range" text="The lowest and highest prices traded during today's market session." />
          </dt>
          <dd className="tabular-num">{dayRange}</dd>
        </SpotlightCard>
        <SpotlightCard as="div" className="hero-stat">
          <dt>
            VOLUME
            <HelpTooltip title="Daily Share Volume" text="Total number of shares bought and sold today across the National Stock Exchange (NSE)." />
          </dt>
          <dd className="tabular-num">{volume(effectiveVolume)}</dd>
        </SpotlightCard>
        <SpotlightCard as="div" className="hero-stat">
          <dt>
            52-WEEK RANGE
            <HelpTooltip title="52-Week Range" text="The lowest and highest prices traded over the past 365 trading days (1 full year)." />
          </dt>
          <dd className="tabular-num">{range52}</dd>
        </SpotlightCard>
        <SpotlightCard as="div" className="hero-stat">
          <dt>
            MARKET CAP
            <HelpTooltip title="Market Capitalization" text="Total market worth of all outstanding shares (Share Price × Total Shares) in Crores (₹ Cr)." />
          </dt>
          <dd className="tabular-num">{info?.market_cap ? `₹${(Number(info.market_cap) / 1e7).toLocaleString('en-IN', { maximumFractionDigits: 2 })} Cr` : '—'}</dd>
        </SpotlightCard>
      </dl>
    </section>
  );
}

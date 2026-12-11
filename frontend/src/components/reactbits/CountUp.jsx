import React, { useEffect, useRef, useState } from 'react';

/**
 * ReactBits-style smooth numeric ticker for monetary and metric values.
 * Respects `prefers-reduced-motion` and avoids jitter during rapid updates.
 */
export default function CountUp({
  value,
  decimals = 2,
  prefix = '',
  suffix = '',
  duration = 520,
  locale = 'en-IN',
  fallback = '—',
  className = '',
}) {
  const numericTarget = Number(value);
  const valid = value !== null && value !== undefined && Number.isFinite(numericTarget);
  const [displayVal, setDisplayVal] = useState(() => (valid ? numericTarget : 0));
  const prevRef = useRef(valid ? numericTarget : 0);

  useEffect(() => {
    if (!valid) return undefined;

    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

    if (prefersReduced || duration <= 0) {
      setDisplayVal(numericTarget);
      prevRef.current = numericTarget;
      return undefined;
    }

    const startVal = prevRef.current;
    const delta = numericTarget - startVal;
    if (Math.abs(delta) < 1e-6) {
      setDisplayVal(numericTarget);
      return undefined;
    }

    let rafId = null;
    const startTime = performance.now();

    const step = (now) => {
      const progress = Math.min(1, (now - startTime) / duration);
      // Expo ease-out curve matching ReactBits CountUp feel
      const eased = progress === 1 ? 1 : 1 - Math.pow(2, -10 * progress);
      setDisplayVal(startVal + delta * eased);
      if (progress < 1) {
        rafId = requestAnimationFrame(step);
      } else {
        prevRef.current = numericTarget;
      }
    };

    rafId = requestAnimationFrame(step);
    return () => {
      if (rafId) cancelAnimationFrame(rafId);
      prevRef.current = numericTarget;
    };
  }, [numericTarget, valid, duration]);

  if (!valid) {
    return <span className={className}>{fallback}</span>;
  }

  const formatted = displayVal.toLocaleString(locale, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });

  return (
    <span className={`tabular-nums ${className}`.trim()}>
      {prefix}
      {formatted}
      {suffix}
    </span>
  );
}

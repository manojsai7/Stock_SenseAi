import React from 'react';
import './ShinyBadge.css';

/**
 * ReactBits-inspired subtle metallic sheen badge for model verification & trust indicators.
 */
export default function ShinyBadge({
  children,
  tone = 'emerald',
  icon: Icon,
  className = '',
}) {
  return (
    <span className={`rb-shiny-badge tone-${tone} ${className}`.trim()}>
      {Icon && <Icon size={12} aria-hidden="true" />}
      <span>{children}</span>
    </span>
  );
}

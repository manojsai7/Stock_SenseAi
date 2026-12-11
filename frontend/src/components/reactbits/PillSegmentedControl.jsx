import React from 'react';
import { motion } from 'motion/react';
import { triggerHaptic } from '../../lib/haptics';
import './PillSegmentedControl.css';

/**
 * ReactBits-inspired animated pill segmented dock / tab switcher.
 * Uses Framer/Motion shared layoutId for crisp sliding active states.
 */
export default function PillSegmentedControl({
  items,
  activeId,
  onChange,
  layoutGroup = 'rb-pill-group',
  ariaLabel = 'Workspace Navigation',
  compact = false,
}) {
  return (
    <nav
      className={`rb-pill-dock ${compact ? 'is-compact' : ''}`}
      role="tablist"
      aria-label={ariaLabel}
    >
      {items.map((item) => {
        const Icon = item.icon;
        const isActive = item.id === activeId;
        return (
          <button
            key={item.id}
            type="button"
            role="tab"
            aria-selected={isActive}
            className={`rb-pill-btn ${isActive ? 'is-active' : ''}`}
            onClick={() => {
              if (item.id !== activeId) {
                triggerHaptic('tab');
                onChange?.(item.id);
              }
            }}
          >
            {isActive && (
              <motion.span
                layoutId={layoutGroup}
                className="rb-pill-active-bg"
                transition={{ type: 'spring', stiffness: 460, damping: 34 }}
                aria-hidden="true"
              />
            )}
            <span className="rb-pill-content">
              {Icon && (
                <span className="rb-pill-icon">
                  <Icon size={compact ? 14 : 16} />
                </span>
              )}
              <span className="rb-pill-text">
                <strong>{item.label}</strong>
                {item.kicker && <small>{item.kicker}</small>}
              </span>
              {item.badge && <span className="rb-pill-badge">{item.badge}</span>}
            </span>
          </button>
        );
      })}
    </nav>
  );
}

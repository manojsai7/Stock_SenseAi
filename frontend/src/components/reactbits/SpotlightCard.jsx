import React, { useRef, useState } from 'react';
import './SpotlightCard.css';

/**
 * ReactBits-inspired interactive spotlight card.
 * Tracks subtle pointer coordinates to illuminate the editorial card border and surface
 * without introducing visual noise or overwhelming static charts.
 */
export default function SpotlightCard({
  children,
  className = '',
  spotlightColor = 'rgba(17, 122, 86, 0.08)',
  as: Component = 'div',
  onClick,
  ...rest
}) {
  const cardRef = useRef(null);
  const [coords, setCoords] = useState({ x: 0, y: 0, visible: false });

  const handleMouseMove = (event) => {
    const el = cardRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    setCoords({
      x: event.clientX - rect.left,
      y: event.clientY - rect.top,
      visible: true,
    });
  };

  const handleMouseLeave = () => {
    setCoords((prev) => ({ ...prev, visible: false }));
  };

  return (
    <Component
      ref={cardRef}
      className={`rb-spotlight-card ${className}`.trim()}
      onMouseMove={handleMouseMove}
      onMouseLeave={handleMouseLeave}
      onClick={onClick}
      style={{
        '--rb-spot-x': `${coords.x}px`,
        '--rb-spot-y': `${coords.y}px`,
        '--rb-spot-color': spotlightColor,
        '--rb-spot-opacity': coords.visible ? 1 : 0,
      }}
      {...rest}
    >
      <span className="rb-spotlight-glow" aria-hidden="true" />
      <div className="rb-spotlight-inner">{children}</div>
    </Component>
  );
}

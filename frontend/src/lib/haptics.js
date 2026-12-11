/**
 * Tactile haptic feedback engine for explicit interactions.
 * - Uses navigator.vibrate on supported touch devices with distinct patterns.
 * - Gracefully no-ops in unsupported desktop browsers or when reduced motion is preferred.
 */
export function triggerHaptic(pattern = 'selection') {
  if (typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
    return;
  }
  if (typeof navigator === 'undefined' || typeof navigator.vibrate !== 'function') {
    return;
  }

  let pulses = 8;
  switch (pattern) {
    case 'tab':
      pulses = [6, 14, 6];
      break;
    case 'impact':
      pulses = 14;
      break;
    case 'success':
      pulses = [10, 22, 14];
      break;
    case 'error':
      pulses = [22, 28, 22];
      break;
    case 'subtle':
      pulses = 4;
      break;
    case 'selection':
    default:
      pulses = 8;
      break;
  }

  try {
    navigator.vibrate(pulses);
  } catch {
    /* graceful no-op */
  }
}

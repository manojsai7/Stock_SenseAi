import React from 'react';
import { AlertTriangle, RotateCw } from 'lucide-react';

export default class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }

  componentDidCatch(error, errorInfo) {
    console.error('[ErrorBoundary caught error]:', error, errorInfo);
  }

  handleReset = () => {
    this.setState({ hasError: false, error: null });
  };

  render() {
    if (this.state.hasError) {
      if (this.props.fallback) {
        return this.props.fallback;
      }
      return (
        <section className="fintech-card" style={{ padding: '24px', textAlign: 'center', margin: '16px 0' }}>
          <div style={{ display: 'inline-flex', alignItems: 'center', justifyContent: 'center', color: 'var(--accent-amber)', marginBottom: '12px' }}>
            <AlertTriangle size={28} />
          </div>
          <h3 style={{ color: 'var(--text-primary)', fontSize: '1.05rem', fontWeight: 700, margin: '0 0 8px' }}>
            {this.props.title || 'Component Display Error'}
          </h3>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem', margin: '0 0 16px', maxWidth: '480px', marginLeft: 'auto', marginRight: 'auto' }}>
            {this.state.error?.message || 'An unexpected rendering error occurred in this module.'}
          </p>
          <button
            type="button"
            onClick={this.handleReset}
            className="btn-primary"
          >
            <RotateCw size={13} />
            <span>Reload Module</span>
          </button>
        </section>
      );
    }
    return this.props.children;
  }
}


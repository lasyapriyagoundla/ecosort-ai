import { Component, type ReactNode } from "react";
import { Alert } from "./ui/feedback";

/** Last line of defence: a broken page shows a friendly message instead of a blank screen. */
export class ErrorBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null };
  static getDerivedStateFromError(error: Error) {
    return { error };
  }
  componentDidCatch(error: Error) {
    console.error(error);
  }
  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="mx-auto max-w-xl py-16">
        <Alert title="Something went wrong on this page"
          action={<button className="min-h-11 rounded-[var(--radius-control)] bg-ink px-4 text-sm font-medium text-bg" onClick={() => window.location.reload()}>Reload the page</button>}>
          The page hit an unexpected error. Your checks are safe. Reload and try again, or go back to the home page.
        </Alert>
      </div>
    );
  }
}

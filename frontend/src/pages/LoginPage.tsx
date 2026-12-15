import { useState, type FormEvent } from "react";
import { login } from "../api/auth";
import { messageOf } from "../utils/formatting";

export function LoginPage() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy) return;
    const data = new FormData(event.currentTarget);
    setBusy(true);
    setError("");
    try {
      await login(String(data.get("email")), String(data.get("password")));
    } catch (failure) {
      setError(messageOf(failure));
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="login">
      <form className="panel" onSubmit={submit}>
        <div className="panel-body">
          <h1>Operator console</h1>
          <span className="muted">Sign in to continue</span>
          <label>Email <input name="email" type="email" autoComplete="username" required autoFocus /></label>
          <label>Password <input name="password" type="password" autoComplete="current-password" required /></label>
          {error && <span className="error" role="alert">{error}</span>}
          <button type="submit" className="primary" disabled={busy}>{busy ? "Signing in…" : "Sign in"}</button>
        </div>
      </form>
    </main>
  );
}

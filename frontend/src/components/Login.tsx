import { useState } from "react";
import { login } from "../api";
import { btn, colors } from "./ui";

export function Login() {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await login(email, password);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Sign-in failed");
      setBusy(false);
    }
  };

  const field: React.CSSProperties = {
    padding: "8px 10px", fontSize: 13, borderRadius: 5, border: `1px solid ${colors.borderStrong}`,
    background: colors.bg, color: colors.text, fontFamily: "inherit",
  };

  return (
    <div style={{ height: "100vh", display: "grid", placeItems: "center", background: colors.bg, color: colors.text,
                  fontFamily: "Inter, system-ui, sans-serif" }}>
      <form onSubmit={submit} style={{ width: 300, display: "grid", gap: 10, padding: 24, borderRadius: 8,
                                       background: colors.panel, border: `1px solid ${colors.border}` }}>
        <strong style={{ fontSize: 15 }}>Operator console</strong>
        <span style={{ fontSize: 11, color: colors.muted, marginBottom: 6 }}>Sign in to continue</span>
        <input type="email" placeholder="Email" autoComplete="username" required autoFocus
               value={email} onChange={(e) => setEmail(e.target.value)} style={field} />
        <input type="password" placeholder="Password" autoComplete="current-password" required
               value={password} onChange={(e) => setPassword(e.target.value)} style={field} />
        {error && <span role="alert" style={{ fontSize: 12, color: "#FF9B9B" }}>{error}</span>}
        <button type="submit" disabled={busy}
                style={{ ...btn(true), padding: "8px 10px", fontSize: 13, opacity: busy ? 0.6 : 1 }}>
          {busy ? "Signing in…" : "Sign in"}
        </button>
      </form>
    </div>
  );
}

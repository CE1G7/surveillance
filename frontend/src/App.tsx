import { useCallback, useEffect, useRef, useState, type MouseEvent } from "react";
import { logout, restoreSession } from "./api/auth";
import { useAuth } from "./hooks/useAuth";
import { AdminPage } from "./pages/AdminPage";
import { LoginPage } from "./pages/LoginPage";
import { OperatorPage } from "./pages/OperatorPage";

type View = "operator" | "admin";

function currentView(): View {
  return new URLSearchParams(location.search).get("view") === "admin" ? "admin" : "operator";
}

function viewUrl(view: View) {
  const url = new URL(location.href);
  if (view === "admin") url.searchParams.set("view", "admin");
  else url.searchParams.delete("view");
  return url.pathname + url.search + url.hash;
}

export default function App() {
  const auth = useAuth();
  const [view, setView] = useState(currentView);
  const [minConfidence, setMinConfidence] = useState(0.4);
  const [showZones, setShowZones] = useState(true);
  const dirty = useRef(false);
  const isAdmin = auth.user?.role === "admin";

  useEffect(() => { void restoreSession(); }, []);

  useEffect(() => {
    if (auth.status === "signed-in" && !isAdmin && view === "admin") {
      history.replaceState(null, "", viewUrl("operator"));
      setView("operator");
    }
  }, [auth.status, isAdmin, view]);

  function canLeave() {
    if (dirty.current && !window.confirm("Discard your unsaved changes?")) return false;
    dirty.current = false;
    return true;
  }

  useEffect(() => {
    function onPopState() {
      const next = currentView();
      if (next === view) return;
      if (canLeave()) setView(next);
      else history.pushState(null, "", viewUrl(view));
    }
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, [view]);

  const setDirty = useCallback((value: boolean) => {
    dirty.current = value;
  }, []);

  function linkTo(next: View) {
    return {
      href: viewUrl(next),
      onClick(event: MouseEvent<HTMLAnchorElement>) {
        if (event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        if (view === next || !canLeave()) return;
        history.pushState(null, "", viewUrl(next));
        setView(next);
      },
    };
  }

  function signOut() {
    if (!canLeave()) return;
    logout();
    setMinConfidence(0.4);
    setShowZones(true);
  }

  if (auth.status === "loading") return <p className="page-status" role="status">Restoring session…</p>;
  if (auth.status === "signed-out") return <LoginPage />;
  if (view === "admin" && isAdmin) {
    return <AdminPage user={auth.user} operatorLink={linkTo("operator")} onSignOut={signOut} onDirtyChange={setDirty} />;
  }
  return (
    <OperatorPage user={auth.user} adminLink={isAdmin ? linkTo("admin") : undefined} onSignOut={signOut}
                  minConfidence={minConfidence} onConfidenceChange={setMinConfidence}
                  showZones={showZones} onZonesChange={setShowZones} />
  );
}

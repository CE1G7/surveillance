import { useCallback, useEffect, useRef, useState, type MouseEvent } from "react";
import { logout, restoreSession } from "./api/auth";
import type { User } from "./api/types";
import { ConfirmProvider } from "./components/common/ConfirmDialog";
import { useAuth } from "./hooks/useAuth";
import { discardChanges, useConfirm } from "./hooks/useConfirm";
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
  useEffect(() => { void restoreSession(); }, []);

  if (auth.status === "loading") return <p className="page-status" role="status">Restoring session…</p>;
  if (auth.status === "signed-out") return <LoginPage />;
  return <ConfirmProvider key={auth.user.id}><SignedIn user={auth.user} /></ConfirmProvider>;
}

function SignedIn({ user }: { user: User }) {
  const confirm = useConfirm();
  const [view, setView] = useState(currentView);
  const [minConfidence, setMinConfidence] = useState(0.4);
  const [showZones, setShowZones] = useState(true);
  const dirty = useRef(false);
  const isAdmin = user.role === "admin";

  useEffect(() => {
    if (!isAdmin && view === "admin") {
      history.replaceState(null, "", viewUrl("operator"));
      setView("operator");
    }
  }, [isAdmin, view]);

  useEffect(() => {
    async function onPopState() {
      const next = currentView();
      if (next === view) return;
      if (!dirty.current || await confirm(discardChanges)) setView(next);
      else history.pushState(null, "", viewUrl(view));
    }
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, [view, confirm]);

  const setDirty = useCallback((value: boolean) => {
    dirty.current = value;
  }, []);

  function linkTo(next: View) {
    return {
      href: viewUrl(next),
      async onClick(event: MouseEvent<HTMLAnchorElement>) {
        if (event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        if (view === next || (dirty.current && !await confirm(discardChanges))) return;
        history.pushState(null, "", viewUrl(next));
        setView(next);
      },
    };
  }

  async function signOut() {
    if (!await confirm({
      title: "Sign out?",
      message: dirty.current ? "Signing out will discard your unsaved changes." : `You’re signed in as ${user.email}.`,
      confirmLabel: "Sign out",
    })) return;
    logout();
  }

  if (view === "admin" && isAdmin) {
    return <AdminPage user={user} operatorLink={linkTo("operator")} onSignOut={signOut} onDirtyChange={setDirty} />;
  }
  return (
    <OperatorPage user={user} adminLink={isAdmin ? linkTo("admin") : undefined} onSignOut={signOut}
                  minConfidence={minConfidence} onConfidenceChange={setMinConfidence}
                  showZones={showZones} onZonesChange={setShowZones} />
  );
}

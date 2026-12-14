import type { ReactNode } from "react";

export function Panel({ title, children, scroll, badge, toolbar }: {
  title: string;
  children: ReactNode;
  scroll?: boolean;
  badge?: ReactNode;
  toolbar?: ReactNode;
}) {
  return (
    <section className={scroll ? "panel panel-scroll" : "panel"}>
      <header className="panel-heading"><h2>{title}</h2>{badge}</header>
      {toolbar && <div className="panel-toolbar">{toolbar}</div>}
      <div className="panel-body">{children}</div>
    </section>
  );
}

export function DetailRow({ label, children, warn }: { label: string; children: ReactNode; warn?: boolean }) {
  return (
    <>
      <dt>{label}</dt>
      <dd className={warn ? "warning" : undefined}>{children}</dd>
    </>
  );
}

export function StatusBadge({ children, tone }: {
  children: ReactNode;
  tone: "ok" | "warning" | "danger" | "muted";
}) {
  return <span className={`status-badge ${tone}`}>{children}</span>;
}

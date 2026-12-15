import type { ComponentProps, ReactNode } from "react";
import type { User } from "../../api/types";

export type PageLink = Pick<ComponentProps<"a">, "href" | "onClick">;

export function PageHeader({ title, user, children, onSignOut }: {
  title: string;
  user: User;
  children?: ReactNode;
  onSignOut: () => void;
}) {
  return (
    <header className="page-header">
      <div className="page-identity">
        <h1>{title}</h1>
        <span className="muted">{user.name} · {user.role}</span>
      </div>
      <div className="page-toolbar">
        {children}
        <button type="button" onClick={onSignOut}>Sign out</button>
      </div>
    </header>
  );
}

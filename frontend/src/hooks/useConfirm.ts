import { createContext, useContext } from "react";

export interface Confirmation {
  title: string;
  message: string;
  confirmLabel: string;
  variant?: "default" | "danger";
}

export const discardChanges: Confirmation = {
  title: "Discard unsaved changes?",
  message: "Your edits will be lost if you leave this form.",
  confirmLabel: "Discard changes",
  variant: "danger",
};

export const ConfirmContext = createContext<((options: Confirmation) => Promise<boolean>) | null>(null);

export function useConfirm() {
  const confirm = useContext(ConfirmContext);
  if (!confirm) throw new Error("useConfirm requires a ConfirmProvider");
  return confirm;
}

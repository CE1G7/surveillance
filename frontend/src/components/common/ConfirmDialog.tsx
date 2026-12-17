import { useCallback, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { ConfirmContext, type Confirmation } from "../../hooks/useConfirm";
import "../../styles/confirm-dialog.css";

export function ConfirmProvider({ children }: { children: ReactNode }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const pending = useRef<(accepted: boolean) => void>();
  const [options, setOptions] = useState<Confirmation>();

  const confirm = useCallback((request: Confirmation) => {
    if (pending.current) return Promise.resolve(false);
    return new Promise<boolean>((resolve) => {
      pending.current = resolve;
      setOptions(request);
    });
  }, []);

  useLayoutEffect(() => {
    const element = dialog.current;
    if (!element || !options) return;
    element.showModal();
    return () => {
      element.close();
      pending.current?.(false);
      pending.current = undefined;
    };
  }, [options]);

  function finish(accepted: boolean) {
    dialog.current?.close();
    pending.current?.(accepted);
    pending.current = undefined;
    setOptions(undefined);
  }

  return (
    <ConfirmContext.Provider value={confirm}>
      {children}
      <dialog ref={dialog} className="confirm-dialog" aria-labelledby="confirm-title" aria-describedby="confirm-message"
              onCancel={(event) => { event.preventDefault(); finish(false); }}
              onClick={(event) => { if (event.target === event.currentTarget) finish(false); }}>
        {options && (
          <div className="confirm-content">
            <h2 id="confirm-title">{options.title}</h2>
            <p id="confirm-message">{options.message}</p>
            <div className="confirm-actions">
              <button type="button" onClick={() => finish(false)}>Cancel</button>
              <button type="button" className={options.variant === "danger" ? "danger" : "primary"}
                      onClick={() => finish(true)}>{options.confirmLabel}</button>
            </div>
          </div>
        )}
      </dialog>
    </ConfirmContext.Provider>
  );
}

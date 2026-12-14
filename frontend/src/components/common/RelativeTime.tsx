import { useSyncExternalStore } from "react";
import { ago } from "../../utils/formatting";

const listeners = new Set<() => void>();
let timer: ReturnType<typeof setInterval> | undefined;

function subscribe(listener: () => void) {
  listeners.add(listener);
  timer ??= setInterval(() => listeners.forEach((notify) => notify()), 1000);
  return () => {
    listeners.delete(listener);
    if (!listeners.size) {
      clearInterval(timer);
      timer = undefined;
    }
  };
}

export function RelativeTime({ date }: { date: string }) {
  const label = useSyncExternalStore(subscribe, () => ago(date));
  return <time dateTime={date} title={new Date(date).toLocaleString()}>{label}</time>;
}

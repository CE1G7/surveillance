import { useSyncExternalStore } from "react";
import { getAuth, subscribeAuth } from "../api/auth";

export function useAuth() {
  return useSyncExternalStore(subscribeAuth, getAuth);
}

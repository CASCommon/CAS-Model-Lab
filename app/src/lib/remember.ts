// State that should survive a visit to another page, such as filters and half-written prompts. It is gone when the app
// is closed.

import { useState, type Dispatch, type SetStateAction } from "react";

const kept = new Map<string, unknown>();

export function useRemembered<T>(key: string, initial: T): [T, Dispatch<SetStateAction<T>>] {
  const [value, setValue] = useState<T>(() => (kept.has(key) ? (kept.get(key) as T) : initial));
  kept.set(key, value);
  return [value, setValue];
}

export function remember<T>(key: string, value: T): void {
  kept.set(key, value);
}

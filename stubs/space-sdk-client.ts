// Stub for the private @hatch/space-sdk/client, used only for the
// standalone (tuziki.com/race) build outside the Muse Space runtime.
// The game itself talks to the Go sync server directly; the Space SDK
// surface it touches is just the shared QueryClient, the viewer name
// (nickname prefill) and the typed action client (unused at runtime
// on the standalone page).
import { QueryClient } from "@tanstack/react-query";

export const spaceQueryClient = new QueryClient();

export function useSpaceViewer(): { you?: { name?: string } } | null {
  return null;
}

export function createActionClient<T = unknown>(): T {
  return new Proxy(
    {},
    {
      get() {
        return () =>
          Promise.reject(new Error("Space actions are unavailable in the standalone build"));
      },
    },
  ) as T;
}

export type ApiRequest<T = unknown, K extends keyof T = keyof T> = unknown;
export type ApiResponse<T = unknown, K extends keyof T = keyof T> = unknown;
